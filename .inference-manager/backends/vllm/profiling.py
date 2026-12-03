"""Native vLLM throughput profiling, loaded without importing its runtime."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any


# audit: purpose=benchmark.run,metrics.aggregate; effects=filesystem,network,state,unknown; role=plugin-hook
def profile_requests(
    *,
    base_url: str,
    model: str,
    tokenizer: str,
    mode: str,
    runs: int,
    pp_tokens: int,
    tg_tokens: int,
    temperature: float | None,
    concurrent: int,
    headers: Mapping[str, str],
) -> dict[str, Any]:
    trials: list[dict[str, Any]] = []
    errors: list[str] = []
    for _trial in range(runs):
        try:
            native = run_vllm_bench_serve_once(
                base_url,
                model,
                tokenizer,
                mode,
                pp_tokens,
                tg_tokens,
                temperature,
                concurrent,
                headers,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")
            continue
        completed_requests = int(native.get("completed") or 0)
        failed_requests = int(native.get("failed") or 0)
        if failed_requests or completed_requests != concurrent:
            errors.append(
                f"native benchmark completed {completed_requests}/{concurrent} requests"
            )
            continue
        trials.append(native)
    if not trials:
        raise RuntimeError(
            errors[-1] if errors else "vllm bench serve produced no trials"
        )

    durations = [float(trial.get("duration") or 0) for trial in trials]
    input_tokens = [int(trial.get("total_input_tokens") or 0) for trial in trials]
    output_tokens = [int(trial.get("total_output_tokens") or 0) for trial in trials]
    pp_rates = [
        tokens / duration if duration else 0
        for tokens, duration in zip(input_tokens, durations, strict=True)
    ]
    if mode == "tg":
        decode_windows = [_decode_window(trial) for trial in trials]
        tg_rates = [tokens / seconds for tokens, seconds in decode_windows]
    else:
        decode_windows = [(tokens, duration) for tokens, duration in zip(output_tokens, durations, strict=True)]
        tg_rates = [float(trial.get("output_throughput") or 0) for trial in trials]
    drafts = [int(trial.get("spec_decode_num_drafts") or 0) for trial in trials]
    draft_tokens = [int(trial.get("spec_decode_draft_tokens") or 0) for trial in trials]
    accepted = [int(trial.get("spec_decode_accepted_tokens") or 0) for trial in trials]
    acceptance = [
        accepted_count / draft_count
        for accepted_count, draft_count in zip(accepted, drafts, strict=True)
        if draft_count
    ]
    position_lists = [
        trial.get("spec_decode_per_position_acceptance_rates") or [] for trial in trials
    ]
    position_count = max((len(values) for values in position_lists), default=0)

    # audit: purpose=metrics.aggregate; effects=pure; role=internal
    def mean(values: list[float]) -> float:
        return statistics.fmean(values) if values else 0.0

    # audit: purpose=metrics.aggregate; effects=pure; role=internal
    def std(values: list[float]) -> float:
        return statistics.stdev(values) if len(values) > 1 else 0.0

    total_drafts = sum(drafts)
    total_draft_tokens = sum(draft_tokens)
    total_accepted = sum(accepted)
    return {
        "runs_ok": len(trials),
        "wall_seconds": sum(durations),
        "prompt_tokens": sum(input_tokens),
        "generation_tokens": sum(output_tokens),
        "errors": errors,
        "phases": {
            "prefill_tokens": sum(input_tokens),
            "prefill_seconds": sum(durations),
            "pp_tps": mean(pp_rates),
            "pp_tps_std": std(pp_rates),
            "decode_tokens": sum(tokens for tokens, _ in decode_windows),
            "decode_seconds": sum(seconds for _, seconds in decode_windows),
            "tg_tps": mean(tg_rates),
            "tg_tps_std": std(tg_rates),
        },
        "speculative": {
            "drafts": total_drafts,
            "draft_tokens": total_draft_tokens,
            "accepted": total_accepted,
            "accept_rate": (
                total_accepted / total_draft_tokens if total_draft_tokens else 0
            ),
            "avg_accepted": total_accepted / total_drafts if total_drafts else 0,
            "avg_accepted_std": std(acceptance),
            "mean_accept_len": 1 + total_accepted / total_drafts if total_drafts else 0,
            **{
                f"pos{position}_rate": mean(
                    [
                        float(values[position])
                        for values in position_lists
                        if position < len(values)
                    ]
                )
                for position in range(position_count)
            },
        },
    }


# audit: purpose=metrics.parse; effects=pure; role=internal
def _decode_window(trial: Mapping[str, Any]) -> tuple[int, float]:
    """Bound generation across requests; other requests may still be prefilling."""
    starts = trial["start_times"]
    ttfts = trial["ttfts"]
    latencies = trial["latencies"]
    lengths = trial["output_lens"]
    if not starts or len(starts) != len(ttfts) or len(starts) != len(latencies) or len(starts) != len(lengths):
        raise ValueError("vLLM benchmark did not return complete per-request timings")
    first = min(start + ttft for start, ttft in zip(starts, ttfts, strict=True))
    last = max(start + latency for start, latency in zip(starts, latencies, strict=True))
    tokens = sum(max(length - 1, 0) for length in lengths)
    if last <= first or tokens <= 0:
        raise ValueError("vLLM benchmark returned an empty decode window")
    return tokens, last - first


# audit: purpose=benchmark.run; effects=filesystem,network,state,unknown; role=internal
def run_vllm_bench_serve_once(
    base_url: str,
    model: str,
    tokenizer: str,
    mode: str,
    pp_tokens: int,
    tg_tokens: int,
    temperature: float | None,
    concurrent: int,
    headers: Mapping[str, str],
) -> dict[str, Any]:
    arguments = [
        "--backend",
        "openai",
        "--base-url",
        base_url,
        "--endpoint",
        "/v1/completions",
        "--model",
        model,
        "--tokenizer",
        tokenizer,
        "--dataset-name",
        "random",
        "--random-input-len",
        str(pp_tokens),
        "--random-output-len",
        str(1 if mode == "pp" else tg_tokens),
        "--random-range-ratio",
        "0",
        "--num-prompts",
        str(concurrent),
        "--num-warmups",
        "1",
        "--max-concurrency",
        str(concurrent),
        "--request-rate",
        "inf",
        "--ignore-eos",
        "--disable-tqdm",
        "--save-detailed",
        "--request-id-prefix",
        f"inference-manager-{os.getpid()}-{time.time_ns()}-",
    ]
    if temperature is not None:
        arguments.extend(("--temperature", str(temperature)))
    for key, value in {"Authorization": "Bearer dummy", **headers}.items():
        arguments.extend(("--header", f"{key}={value}"))
    return run_native_vllm_bench(arguments)


# audit: purpose=benchmark.run; effects=filesystem,network,state,unknown; role=internal
def run_native_vllm_bench(arguments: list[str]) -> dict[str, Any]:
    from inference_manager.config import config_environment, find_config_dir, huggingface_cache_dir
    from inference_manager.registry import Registry
    from inference_manager.runtime import python_executable

    config_dir = find_config_dir()
    env = config_environment(config_dir)
    registry = Registry(config_dir, huggingface_cache_dir(config_dir, env))
    record = registry.get_model(arguments[arguments.index('--model') + 1])
    config = registry.resolve_configuration(record)
    runtime = Path(config['paths']['runtime'])
    child_env = dict(config['environment'])
    code = '''
import contextlib, json, sys
from vllm.benchmarks.serve import add_cli_args, main
from vllm.utils.argparse_utils import FlexibleArgumentParser
arguments = json.load(sys.stdin)
parser = FlexibleArgumentParser(add_help=False)
add_cli_args(parser)
with contextlib.redirect_stdout(sys.stderr):
    result = main(parser.parse_args(arguments))
print(json.dumps(result))
'''
    result = subprocess.run(
        [str(python_executable(runtime)), '-c', code], input=json.dumps(arguments),
        capture_output=True, text=True, env=child_env,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or 'vLLM benchmark failed')
    return json.loads(result.stdout)


# audit: purpose=config.resolve; effects=pure; role=internal
def speculative_tokens(value: Any) -> int:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return 0
    if not isinstance(value, dict):
        return 0
    return non_negative_int(str(value.get("num_speculative_tokens", 0)))


# audit: purpose=config.validate; effects=pure; role=internal
def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return parsed


# audit: purpose=config.resolve; effects=pure; role=internal
def mtp_tokens_for_load_args(load_args: dict[str, str]) -> int:
    if value := load_args.get("speculative-config.num_speculative_tokens"):
        return non_negative_int(value)
    return speculative_tokens(load_args.get("speculative-config"))


# audit: purpose=config.resolve; effects=pure; role=internal
def mtp_skip_key(load_args: dict[str, str]) -> tuple[tuple[str, str], ...]:
    key_args = dict(load_args)
    key_args.pop("speculative-config.num_speculative_tokens", None)
    try:
        speculative = json.loads(key_args.get("speculative-config", "{}"))
    except json.JSONDecodeError:
        speculative = {}
    if isinstance(speculative, dict):
        speculative.pop("num_speculative_tokens", None)
        key_args["speculative-config"] = json.dumps(speculative, sort_keys=True)
    return tuple(sorted(key_args.items()))


PROFILE_COLUMNS = {
    "speculative-config": ("mtp_tokens", "MTP"),
    "speculative-config.num_speculative_tokens": (
        "speculative_config.num_speculative_tokens",
        "spec tokens",
    ),
    "gpu-memory-utilization": ("gpu_memory_utilization", "GPU util"),
}
PROFILE_DEFAULT_COLUMNS = (
    ("attention_backend", "attention"),
    ("moe_backend", "moe"),
    ("mtp_moe_backend", "mtp moe"),
    ("mtp_tokens", "mtp"),
    ("kv_cache_dtype", "kv"),
)


# audit: purpose=config.resolve; effects=pure; role=plugin-hook
def profile_metadata(record, load_args, current_record=None):
    configured_spec = (record.get("args") or {}).get("speculative-config")
    tokens = speculative_tokens(load_args.get("speculative-config", configured_spec))
    if nested := load_args.get("speculative-config.num_speculative_tokens"):
        tokens = non_negative_int(nested)
    current_args = (current_record or {}).get("args") or {}
    return {
        "attention_backend": load_args.get("attention-backend", ""),
        "moe_backend": load_args.get("moe-backend", ""),
        "mtp_tokens": tokens,
        "mtp_moe_backend": "",
        "kv_cache_dtype": str(
            current_args.get("kv-cache-dtype") or load_args.get("kv-cache-dtype", "")
        ),
        "kv_cache_layout": str(
            current_args.get("kv-cache-layout") or load_args.get("kv-cache-layout", "")
        ),
    }


# audit: purpose=benchmark.evaluate; effects=pure; role=plugin-hook
def profile_skip_reason(load_args, failed_load_args):
    if mtp_tokens_for_load_args(load_args) > 0:
        key = mtp_skip_key(load_args)
        # ponytail: scan failed cases; index these only if very large matrices need it.
        if any(mtp_skip_key(failed) == key for failed in failed_load_args):
            return "skipped after earlier load failure for this MTP backend prefix"
    return None
