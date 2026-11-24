"""Offline replay checks; the only HTTP test talks to a temporary fake server."""
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest

from tools.replay_last_call import main, output_messages, prepare, send_once


def turn():
    return {'id': 'chat-1', 'chat': {'history': {'currentId': 'a', 'messages': {
        'u': {'id': 'u', 'parentId': None, 'role': 'user', 'content': 'finish my task'},
        'a': {'id': 'a', 'parentId': 'u', 'role': 'assistant', 'output': [
            {'type': 'reasoning', 'content': [{'text': 'two hours of previous thought'}]},
            {'type': 'function_call', 'call_id': 'c1', 'name': 'write_file',
             'arguments': {'path': '/never/write/this', 'content': 'existing work'}, 'status': 'completed'},
            {'type': 'function_call_output', 'call_id': 'c1',
             'output': [{'type': 'input_text', 'text': 'file already written'}]},
            {'type': 'reasoning', 'content': [{'text': 'FAILED CONTINUATION'}]},
            {'type': 'message', 'content': [{'type': 'output_text', 'text': 'partial failed answer'}]},
        ]},
        'other-branch': {'id': 'other-branch', 'parentId': 'u', 'role': 'assistant', 'content': 'do not include'},
    }}, 'params': {'temperature': 0, 'function_calling': 'native'}}}


class ReplayTests(unittest.TestCase):
    def test_last_call_keeps_history_but_not_failed_continuation_or_other_branch(self):
        original = turn()
        saved = deepcopy(original)
        payload, reconstructed, selected = prepare([original], model='our-model')
        self.assertTrue(reconstructed)
        self.assertEqual(selected, 'a')
        self.assertEqual(payload['temperature'], 0)
        self.assertNotIn('function_calling', payload)
        self.assertEqual([m['role'] for m in payload['messages']], ['user', 'assistant', 'tool'])
        self.assertEqual(payload['messages'][-1]['content'], 'file already written')
        self.assertNotIn('FAILED CONTINUATION', json.dumps(payload))
        self.assertNotIn('do not include', json.dumps(payload))
        self.assertEqual(original, saved)

    def test_parallel_tools_and_multiple_rounds(self):
        def call(i):
            return {'type': 'function_call', 'call_id': i, 'name': 'read', 'arguments': '{}'}
        def result(i):
            return {'type': 'function_call_output', 'call_id': i, 'output': 'saved result'}
        messages = output_messages([call('a'), call('b'), result('b'), result('a'),
            {'type': 'message', 'content': [{'type': 'output_text', 'text': 'next round'}]},
            call('c'), result('c')])
        self.assertEqual([len(m.get('tool_calls', [])) for m in messages], [2, 0, 0, 1, 0])
        for items in ([call('a')], [result('a')], [call('a'), call('b'), result('a')],
                      [call('a'), result('a'), result('a')]):
            with self.assertRaisesRegex(ValueError, 'tool batch'):
                output_messages(items)

    def test_incomplete_parallel_batch_and_unsupported_context_rejected(self):
        chat = turn()
        output = chat['chat']['history']['messages']['a']['output']
        output.insert(2, {'type': 'function_call', 'call_id': 'missing', 'name': 'read', 'arguments': '{}'})
        with self.assertRaisesRegex(ValueError, 'tool batch'):
            prepare(chat, model='our-model')
        chat = turn()
        chat['chat']['history']['messages']['u']['files'] = [{'id': 'attachment'}]
        with self.assertRaisesRegex(ValueError, 'Attachments'):
            prepare(chat, model='our-model')
        chat = turn()
        chat['chat']['history']['messages']['u']['parentId'] = 'a'
        with self.assertRaisesRegex(ValueError, 'cyclic'):
            prepare(chat, model='our-model')

    def test_raw_request_preserves_original_parameters_and_all_messages(self):
        request = {'model': 'our-model', 'messages': [{'role': 'user', 'content': 'original'}],
                   'temperature': 0.7, 'seed': 123, 'max_tokens': 80000,
                   'tools': [{'type': 'function', 'function': {'name': 'write_file'}}]}
        payload, reconstructed, _ = prepare(request)
        self.assertFalse(reconstructed)
        self.assertEqual(payload, request | {'stream': True})

    def test_prepare_only_private_output_and_never_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            source, dest = Path(directory) / 'chat.json', Path(directory) / 'request.json'
            source.write_text(json.dumps(turn()))
            args = [str(source), '--model', 'our-model', '--out', str(dest)]
            self.assertEqual(main(args), 0)
            self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
            before = dest.read_bytes()
            self.assertEqual(main(args), 1)
            self.assertEqual(dest.read_bytes(), before)
            self.assertEqual(main(args + ['--send']), 1)

    def test_single_http_call_never_executes_returned_tools_or_retries_errors(self):
        received = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self.send_response(200)
                self.end_headers()
                if len(received) == 1:
                    self.wfile.write(b'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"write_file","arguments":"{}"}}]}}]}\n\ndata: [DONE]\n\n')
                else:
                    self.wfile.write(b'data: {"error":{"message":"engine died"}}\n\n')
            def log_message(self, *args):
                pass
        server = HTTPServer(('127.0.0.1', 0), Handler)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            endpoint = f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
            with tempfile.TemporaryDirectory() as directory:
                payload = {'model': 'our-model', 'messages': [{'role': 'user', 'content': 'test'}], 'stream': True}
                path = Path(directory) / 'response.sse'
                send_once(payload, endpoint, path, 5)
                self.assertIn(b'write_file', path.read_bytes())
                self.assertEqual(len(received), 1)
                with self.assertRaisesRegex(ValueError, 'No retry'):
                    send_once(payload, endpoint, Path(directory) / 'failed.sse', 5)
                self.assertEqual(len(received), 2)
        finally:
            server.shutdown()
            server.server_close()
            worker.join()


if __name__ == '__main__':
    unittest.main()
