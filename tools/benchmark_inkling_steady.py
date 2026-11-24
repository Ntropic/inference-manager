"""Measure output while all concurrent requests are generating.

Run with the managed vLLM runtime's Python; this needs its tokenizer packages.
"""
import argparse
import asyncio
import json
import time
import uuid

import aiohttp
from transformers import AutoTokenizer
from vllm.benchmarks.datasets.datasets import RandomDataset

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model")
parser.add_argument("tokenizer")
parser.add_argument("--url", default="http://127.0.0.1:8000")
args = parser.parse_args()
tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
prompt = RandomDataset(random_seed=0).sample(
    tokenizer, num_requests=1, input_len=8192, output_len=512
)[0].prompt


async def request(session):
    payload = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": 512,
        "temperature": 0,
        "seed": 42,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "cache_salt": str(uuid.uuid4()),
    }
    events = []
    async with session.post(args.url.rstrip("/") + "/v1/completions", json=payload) as response:
        if response.status != 200:
            raise RuntimeError(await response.text())
        async for line in response.content:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            choices = json.loads(data).get("choices") or []
            if choices:
                count = len(choices[0].get("token_ids") or [])
                if count:
                    events.append((time.monotonic(), count))
    if not events:
        raise RuntimeError("no token events")
    return events


async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        await request(session)
        for concurrency in (1, 4):
            for trial in range(1, 4):
                started = time.monotonic()
                jobs = await asyncio.gather(*(request(session) for _ in range(concurrency)))
                first = max(events[0][0] for events in jobs)
                last = min(events[-1][0] for events in jobs)
                if last <= first:
                    raise RuntimeError("no common generation interval")
                tokens = sum(count for events in jobs for when, count in events if first < when <= last)
                print(json.dumps({
                    "concurrency": concurrency,
                    "trial": trial,
                    "steady_tokens_per_s": tokens / (last - first),
                    "interval_s": last - first,
                    "tokens": tokens,
                    "elapsed_s": time.monotonic() - started,
                    "total_generated": [sum(count for _, count in events) for events in jobs],
                }), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
