#!/usr/bin/env python3
"""Prepare/replay one completion after an Open WebUI turn's last tool round.

Input: one chat JSON export (history.messages + assistant.output), or an exact
backend /v1/chat/completions request body. Exports are reconstructions, not wire
captures: model/global prompts, filters, RAG, tools and sampling defaults may be
missing. Text-only exports are supported; unsupported content fails closed.

No requests are sent without --send. Tools are never executed by this script.
The original chat is never modified. Requires only Python's standard library.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import http.client
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit


PARAMETERS = {
    'temperature', 'top_p', 'top_k', 'min_p', 'seed', 'max_tokens',
    'max_completion_tokens', 'stop', 'presence_penalty', 'frequency_penalty',
    'repetition_penalty', 'tools', 'tool_choice', 'parallel_tool_calls',
    'response_format', 'logit_bias', 'reasoning_effort', 'chat_template_kwargs',
    'n', 'logprobs', 'top_logprobs',
}


def text_content(value, part_type):
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or any(
        not isinstance(p, dict) or p.get('type') != part_type
        or not isinstance(p.get('text'), str) for p in value
    ):
        raise ValueError('Unsupported/non-text content; use an exact backend request capture.')
    return ''.join(p['text'] for p in value)


def output_messages(items):
    """Narrow text-only counterpart of Open WebUI convert_output_to_messages.

    Source: open-webui/backend/open_webui/utils/misc.py (reviewed 2026-10-06).
    Preserve complete parallel tool batches; never silently discard orphan calls.
    Reasoning display blocks are omitted, matching its default reasoning_format.
    """
    messages, content, calls, results = [], [], [], []

    def flush():
        ids = [call['id'] for call in calls]
        result_ids = [result['tool_call_id'] for result in results]
        if (len(set(ids)) != len(ids) or len(set(result_ids)) != len(result_ids)
                or set(ids) != set(result_ids)):
            raise ValueError('Incomplete/duplicate tool batch; need every saved tool result.')
        if content or calls:
            message = {'role': 'assistant', 'content': '\n'.join(content)}
            if calls:
                message['tool_calls'] = list(calls)
            messages.append(message)
        messages.extend(results)
        content.clear()
        calls.clear()
        results.clear()

    for item in items:
        kind = item.get('type')
        if kind not in {'function_call', 'function_call_output'} and results:
            flush()
        if kind == 'message':
            content.append(text_content(item.get('content', []), 'output_text'))
        elif kind == 'reasoning':
            continue
        elif kind in {'function_call', 'function_call_output'}:
            call_id = item.get('call_id')
            if not isinstance(call_id, str) or not call_id:
                raise ValueError('Tool record is missing call_id.')
            if kind == 'function_call':
                if item.get('status') not in {None, 'completed', 'failed', 'rejected'}:
                    raise ValueError('Tool call was not completed; use an exact request capture.')
                arguments = item.get('arguments', '{}')
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                if not item.get('name'):
                    raise ValueError('Tool call is missing its name.')
                calls.append({'id': call_id, 'type': 'function', 'function': {
                    'name': item['name'], 'arguments': arguments}})
            else:
                results.append({'role': 'tool', 'tool_call_id': call_id,
                                'content': text_content(item.get('output', []), 'input_text')})
        else:
            raise ValueError(f'Unsupported output type {kind!r}; use an exact request capture.')
    flush()
    return messages


def prepare(document, *, chat_id=None, message_id=None, model=None, params=None):
    document = deepcopy(document)
    if isinstance(document, dict) and isinstance(document.get('model'), str) and 'messages' in document:
        if any(key in document for key in ('chat_id', 'history', 'features', 'files', 'metadata')):
            raise ValueError('This looks like a WebUI frontend request, not a backend capture.')
        if chat_id or message_id:
            raise ValueError('Chat/message selectors do not apply to an exact request body.')
        payload, reconstructed, selected = document, False, 'supplied request body'
    else:
        chats = document if isinstance(document, list) else [document]
        if chat_id:
            chats = [c for c in chats if c.get('id') == chat_id or c.get('chat', {}).get('id') == chat_id]
        if len(chats) != 1 or not isinstance(chats[0], dict):
            raise ValueError('Select exactly one exported chat with --chat-id.')
        chat = chats[0].get('chat', chats[0])
        if chat.get('files'):
            raise ValueError('Chat attachments present; use an exact backend request capture.')
        history = chat.get('history', {})
        stored = history.get('messages', {})
        selected = message_id or history.get('currentId')
        if not selected or selected not in stored or stored[selected].get('role') != 'assistant':
            raise ValueError('Select the failing assistant turn with --message-id.')
        branch, seen, cursor = [], set(), selected
        while cursor is not None:
            if cursor in seen or cursor not in stored:
                raise ValueError('Broken/cyclic message ancestry in export.')
            seen.add(cursor)
            entry = stored[cursor]
            if 'parentId' not in entry:
                raise ValueError('Missing parentId; cannot safely reconstruct the branch.')
            branch.append(entry)
            cursor = entry['parentId']
        branch.reverse()
        messages = []
        saved_params = chat.get('params') or {}
        system = saved_params.get('system')
        if system:
            if not isinstance(system, str):
                raise ValueError('Unsupported system prompt in export.')
            messages.append({'role': 'system', 'content': system})
        for index, entry in enumerate(branch):
            if entry.get('files') or entry.get('sources') or entry.get('contextSummary') or entry.get('context_summary'):
                raise ValueError('Attachments/RAG/compaction present; use an exact backend request capture.')
            output = entry.get('output')
            if index == len(branch) - 1:
                if not isinstance(output, list):
                    raise ValueError('No structured output/tool history saved for this turn.')
                boundaries = [i for i, item in enumerate(output) if item.get('type') == 'function_call_output']
                if not boundaries:
                    raise ValueError('No saved tool result to resume after in this turn.')
                # Exclude the failed continuation: trailing reasoning/text/tool calls
                # belong to the request we are replaying, not its input.
                output = output[:boundaries[-1] + 1]
            if output:
                messages.extend(output_messages(output))
            else:
                if entry.get('tool_calls') or entry.get('tool_call_id'):
                    raise ValueError('Legacy tool history unsupported; use an exact request capture.')
                content = text_content(entry.get('content', ''), 'text')
                if '<details' in content or '<think>' in content:
                    raise ValueError('Rendered tool/reasoning markup is not a request; use a structured export.')
                messages.append({'role': entry['role'], 'content': content})
        if not messages or messages[-1]['role'] != 'tool':
            raise ValueError('Replay must end at a complete tool-result boundary.')
        if not model:
            raise ValueError('Use --model with the inference-manager model selector (not a WebUI alias).')
        payload = {key: value for key, value in saved_params.items()
                   if key in PARAMETERS and value is not None}
        payload['messages'] = messages
        reconstructed = True
    if params:
        if not isinstance(params, dict) or set(params) - PARAMETERS:
            raise ValueError('--params must contain only generation parameters and tool definitions.')
        payload.update(params)
    if model:
        payload['model'] = model
    if not payload.get('model') or not isinstance(payload.get('messages'), list) or not payload['messages']:
        raise ValueError('A nonempty model and messages list are required.')
    payload['stream'] = True  # Transport only; preserve sampling and tool choice.
    return payload, reconstructed, selected


def private_file(path):
    """Never overwrite a capture or follow an existing symlink; payloads are private."""
    return os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb')


def send_once(payload, endpoint, response_path, timeout):
    url = urlsplit(endpoint)
    if (url.scheme not in {'http', 'https'} or not url.hostname or url.username or url.password
            or url.path != '/v1/chat/completions' or url.query or url.fragment):
        raise ValueError('Endpoint must be the direct inference-manager /v1/chat/completions URL.')
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
    headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
    if key := os.environ.get('INFERENCE_MANAGER_PUBLIC_API_KEY'):
        headers['Authorization'] = f'Bearer {key}'
    cls = http.client.HTTPSConnection if url.scheme == 'https' else http.client.HTTPConnection
    connection = cls(url.hostname, url.port, timeout=timeout)
    try:
        with private_file(response_path) as saved:
            # No redirects, retries, chat mutation, or tool execution.
            connection.request('POST', url.path, body=data, headers=headers)
            response = connection.getresponse()
            print(f'HTTP {response.status}; saving response to {response_path}', flush=True)
            done, error = False, False
            while line := response.readline():
                saved.write(line)
                saved.flush()
                if line.startswith(b'data:'):
                    event = line[5:].strip()
                    if event == b'[DONE]':
                        done = True
                        break
                    try:
                        error |= 'error' in json.loads(event)
                    except (ValueError, TypeError):
                        pass
            if response.status != 200 or error or not done:
                raise ValueError(f'Request failed or stream ended without [DONE]; inspect {response_path}. No retry sent.')
    finally:
        connection.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='chat export or exact backend request JSON')
    parser.add_argument('--chat-id', help='required when an export contains several chats')
    parser.add_argument('--message-id', help='assistant turn; defaults to history.currentId')
    parser.add_argument('--model', help='inference-manager selector; required for chat exports')
    parser.add_argument('--params', type=Path, help='optional JSON with original sampling parameters/tool schemas')
    parser.add_argument('--out', type=Path, required=True, help='new private replay request file; never overwritten')
    parser.add_argument('--send', action='store_true', help='send exactly one request after preparing it')
    parser.add_argument('--allow-reconstructed', action='store_true', help='acknowledge that a chat export is not an exact request capture')
    parser.add_argument('--endpoint', default='http://127.0.0.1:8000/v1/chat/completions')
    parser.add_argument('--timeout', type=float, default=10800, help='socket inactivity timeout in seconds for long reasoning; no retries')
    args = parser.parse_args(argv)
    try:
        if args.timeout <= 0:
            raise ValueError('--timeout must be positive.')
        payload, reconstructed, selected = prepare(
            json.loads(args.input.read_text()), chat_id=args.chat_id, message_id=args.message_id,
            model=args.model, params=json.loads(args.params.read_text()) if args.params else None)
        if reconstructed:
            print('WARNING: reconstructed from chat; original injected prompts, tool schemas, reasoning policy, '
                  'filters and sampling settings may be missing.', file=sys.stderr)
            if args.send and not args.allow_reconstructed:
                raise ValueError('Review the reconstruction and pass --allow-reconstructed to send it.')
        data = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode()
        with private_file(args.out) as out:
            out.write(data + b'\n')
        print(f'Prepared {selected}: {len(payload["messages"])} messages, {len(data):,} bytes -> {args.out}')
        if args.send:
            send_once(payload, args.endpoint, Path(str(args.out) + '.response.sse'), args.timeout)
            print('Completed one model invocation. No tools were executed.')
        else:
            print('Nothing sent. Use --send on the same original input with a new --out path when ready.')
        return 0
    except (ValueError, OSError, KeyError, TypeError, AttributeError, http.client.HTTPException) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
