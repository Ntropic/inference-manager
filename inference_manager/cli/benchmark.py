from __future__ import annotations

import argparse
import concurrent.futures as futures
import importlib
import importlib.util
import json
import math
import numbers
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from inference_manager.config import package_resource, resolve_path
from inference_manager.dependencies import dependency_group
from inference_manager.cli.context import (
    CONFIG_DIR,
    ENV,
    HF_CACHE_DIR,
    RUNTIME_VENV,
    expected_runtime_versions,
    huggingface_token,
    local_registry,
    manager_command,
    send_completion,
    read_control_url,
    runtime_versions,
)


BENCHMARK_ROOT = resolve_path(
    CONFIG_DIR, ENV.get("INFERENCE_MANAGER_BENCHMARK_ROOT", "benchmarks")
)
BENCHMARK_FILES_DIR = BENCHMARK_ROOT / "benchmark-files"
BENCHMARK_OUTPUT_DIR = BENCHMARK_ROOT / "benchmark-results"
BENCHMARK_CONFIG_DIR = CONFIG_DIR / "benchmarks"
BENCHMARK_VENV_ENV = "INFERENCE_MANAGER_BENCHMARK_VENV"
EVAL_OUTPUT_DIR = BENCHMARK_FILES_DIR / "eval-results"
EVAL_TOOLS = {name: dependency_group(name) for name in ("livecodebench", "terminal-bench")}
BENCHMARK_PACKAGES = dependency_group("benchmark")
BENCHMARK_CONFIG_FIELDS = [
    "backend",
    "source_model",
    "load_target",
    "args",
]
BENCHMARK_PROMPT_CORPORA = {
    "wikitext2": {
        "summary": "clean Wikipedia language modeling text",
        "path": "Salesforce/wikitext",
        "name": "wikitext-2-raw-v1",
        "split": "test",
        "field": "text",
    },
    "tinystories": {
        "summary": "short simple synthetic stories",
        "path": "roneneldan/TinyStories",
        "name": None,
        "split": "validation",
        "field": "text",
    },
    "fineweb": {
        "summary": "large high-quality web text",
        "path": "HuggingFaceFW/fineweb",
        "name": "sample-10BT",
        "split": "train",
        "field": "text",
    },
    "redpajama-v2": {
        "summary": "massive CommonCrawl pretraining text",
        "path": "togethercomputer/RedPajama-Data-V2",
        "name": None,
        "split": "train",
        "field": "raw_content",
    },
    "the-stack-smol": {
        "summary": "gated small multi-language code corpus",
        "path": "bigcode/the-stack-smol",
        "url": "https://huggingface.co/datasets/bigcode/the-stack-smol",
        "name": None,
        "split": "train",
        "field": "content",
    },
    "the-stack-v2": {
        "summary": "gated huge source code corpus",
        "path": "bigcode/the-stack-v2",
        "url": "https://huggingface.co/datasets/bigcode/the-stack-v2",
        "name": None,
        "split": "train",
        "field": "content",
    },
    "starcoderdata": {
        "summary": "gated StarCoder code training corpus",
        "path": "bigcode/starcoderdata",
        "url": "https://huggingface.co/datasets/bigcode/starcoderdata",
        "name": None,
        "split": "train",
        "field": "content",
    },
    "codesearchnet": {
        "summary": "code functions and snippets",
        "path": "irds/codesearchnet",
        "name": None,
        "split": "docs",
        "field": "text",
    },
}
BENCHMARK_TASK_EXAMPLES = [
    "hellaswag",
    "gsm8k",
    "mmlu",
    "arc_easy",
    "arc_challenge",
    "truthfulqa_mc1",
    "winogrande",
]
BENCHMARK_TASK_PRESETS = {
    "smoke": "mmlu_pro,ifeval",
    "parity": "mmlu_pro,mmlu_redux_generative,gpqa_diamond_zeroshot,aime25,ifeval",
}


# audit: purpose=process.launch; effects=process,terminal; role=internal
def run_checked(command: list[str], description: str) -> None:
    print(description, file=sys.stderr, flush=True)
    completed = subprocess.run(command, text=True, check=False)
    if completed.returncode:
        raise SystemExit(f"{description} failed with exit code {completed.returncode}")


# audit: purpose=runtime.install; effects=filesystem,process,terminal; role=internal
def ensure_uv_env(venv: Path, packages: list[str], description: str) -> Path:
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit(
            "missing uv; install uv before using auto-installed benchmark tools"
        )
    from inference_manager.runtime import install_adapter, python_executable

    python = python_executable(venv)
    if not python.exists():
        py_version = f"{sys.version_info.major}.{sys.version_info.minor}"
        run_checked(
            [uv, "venv", "--python", py_version, str(venv)],
            f"creating {description} uv environment",
        )
    requested = list(dict.fromkeys(packages))
    run_checked(
        [uv, "pip", "install", "--python", str(python), *requested],
        f"installing {description} dependencies",
    )
    if venv == RUNTIME_VENV:
        installed = runtime_versions() or {}
        expected = expected_runtime_versions()
        mismatches = [
            name
            for name, value in expected.items()
            if value and installed.get(name) != value
        ]
        if mismatches:
            raise SystemExit(
                "lazy install changed core runtime pins: " + ", ".join(mismatches)
            )
    if venv.is_dir():
        install_adapter(venv)
        metadata = venv / "share/inference-manager/pyproject.toml"
        metadata.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(package_resource("pyproject.toml"), metadata)
    return python


# audit: purpose=runtime.install,cli.dispatch; effects=filesystem,process,terminal; role=internal
def ensure_benchmark_uv_env(skip_quality: bool = False) -> None:
    if os.environ.get(BENCHMARK_VENV_ENV):
        return
    packages = BENCHMARK_PACKAGES if not skip_quality else dependency_group("benchmark-basic")
    tool_env = CONFIG_DIR / "tools" / "benchmark"
    python = ensure_uv_env(tool_env, packages, "benchmark")
    env = os.environ.copy()
    env[BENCHMARK_VENV_ENV] = "1"
    env["PYTHONPATH"] = str(tool_env / "adapter")
    completed = subprocess.run(
        manager_command(*sys.argv[1:], python=python),
        env=env,
        text=True,
        check=False,
    )
    raise SystemExit(completed.returncode)


# audit: purpose=dependencies.inspect; effects=filesystem; role=internal
def benchmark_missing_deps(skip_quality: bool = False) -> list[str]:
    missing = []
    modules = [
        ("yaml", "pyyaml"),
        ("requests", "requests"),
        ("datasets", "datasets"),
    ]
    if not skip_quality:
        modules.extend([("lm_eval", "lm-eval"), ("tenacity", "lm-eval[api]")])
    for module, package in modules:
        if importlib.util.find_spec(module) is None:
            missing.append(package)
    return missing


# audit: purpose=runtime.verify; effects=filesystem,network,process,terminal; role=internal
def check_benchmark_deps(skip_quality: bool = False) -> None:
    ensure_benchmark_uv_env(skip_quality)
    missing = benchmark_missing_deps(skip_quality)
    if missing:
        packages = " ".join(missing)
        raise SystemExit(
            f"missing benchmark dependencies: {', '.join(missing)}; install with: uv pip install {packages}"
        )
    if not skip_quality:
        ensure_benchmark_data()


# audit: purpose=benchmark.run; effects=filesystem,network,terminal; role=internal
def ensure_benchmark_data() -> None:
    nltk = importlib.import_module("nltk")
    data_dir = BENCHMARK_FILES_DIR / "nltk_data"
    try:
        nltk.data.find("tokenizers/punkt_tab/english/", paths=[str(data_dir)])
        return
    except LookupError:
        pass
    for package in ("punkt", "punkt_tab"):
        print(f"installing benchmark data: nltk {package}", file=sys.stderr, flush=True)
        if not nltk.download(package, download_dir=str(data_dir), quiet=True):
            raise SystemExit(f"failed to install nltk data package: {package}")


# audit: purpose=request.prepare; effects=filesystem,network; role=internal
def load_prompt_corpus(
    name: str, limit: int, min_chars: int, max_chars: int
) -> list[str]:
    try:
        spec = BENCHMARK_PROMPT_CORPORA[name]
    except KeyError as exc:
        choices = ", ".join(sorted(BENCHMARK_PROMPT_CORPORA))
        raise SystemExit(
            f"unknown prompt corpus '{name}'; choose one of: {choices}"
        ) from exc
    datasets = importlib.import_module("datasets")
    kwargs = {"split": spec["split"], "streaming": True}
    if spec["name"] is not None:
        kwargs["name"] = spec["name"]
    token = huggingface_token()
    if token is not None:
        kwargs["token"] = token
    try:
        rows = datasets.load_dataset(spec["path"], **kwargs)
    except Exception as exc:  # noqa: BLE001
        message = f"failed to load prompt corpus '{name}' ({spec['path']}): {exc}"
        text = str(exc).lower()
        if ("gated" in text or "access" in text) and spec.get("url"):
            message += f"\nrequest access: {spec['url']}"
        raise SystemExit(message) from exc
    prompts = []
    for row in rows:
        text = str(row.get(spec["field"]) or "").strip()
        if len(text) < min_chars:
            continue
        if max_chars and len(text) > max_chars:
            text = text[:max_chars]
        prompts.append(text)
        if len(prompts) >= limit:
            break
    if not prompts:
        raise SystemExit(f"prompt corpus '{name}' yielded no texts")
    return prompts


# audit: purpose=request.prepare; effects=filesystem,network; role=internal
def resolve_benchmark_prompts(args: argparse.Namespace) -> tuple[str, list[str]]:
    return args.prompt_corpus, load_prompt_corpus(
        args.prompt_corpus,
        args.prompt_limit,
        args.prompt_min_chars,
        args.prompt_max_chars,
    )


# audit: purpose=config.resolve; effects=pure; role=internal
def resolve_benchmark_tasks(args: argparse.Namespace) -> tuple[str, list[str]]:
    task_source = BENCHMARK_TASK_PRESETS.get(args.tasks, args.tasks)
    tasks = [task.strip() for task in task_source.split(",") if task.strip()]
    if not tasks:
        raise SystemExit("--tasks must include at least one lm_eval task")
    return args.tasks, tasks


# audit: purpose=model.resolve; effects=filesystem,unknown; role=internal
def load_benchmark_record(model: str) -> dict:
    from inference_manager.config import config_path

    models_path = config_path(CONFIG_DIR)
    if not models_path.exists():
        raise SystemExit(f"config file not found: {models_path}")
    from inference_manager.registry import RegistryError

    registry = local_registry(CONFIG_DIR, cache_root=HF_CACHE_DIR)
    try:
        record = registry.get_model(model)
    except RegistryError as exc:
        raise SystemExit(str(exc)) from exc
    plugin = registry.backends[record["backend"]]
    if not getattr(plugin, "MODEL_REQUIRED", True) or not getattr(
        plugin, "OPENAI_API", True
    ):
        raise SystemExit(f"'{model}' does not support OpenAI model benchmarks")
    return record


# audit: purpose=data.transform; effects=pure; role=internal
def benchmark_model_info(record: dict) -> dict:
    return {
        "name": record["name"],
        "served_name": record["name"],
        "config": {
            key: record.get(key) for key in BENCHMARK_CONFIG_FIELDS if key in record
        },
        "status": "pending",
    }


# audit: purpose=model.resolve; effects=pure; role=internal
def benchmark_tokenizer_ref(record: dict) -> str:
    return (
        (record.get("args") or {}).get("tokenizer")
        or record.get("load_target")
        or record.get("source_model")
    )


# audit: purpose=path.resolve; effects=filesystem; role=internal
def snapshot_config_paths(record: dict) -> list[Path]:
    from inference_manager.cache import is_local_model, repo_dir_for_record
    from inference_manager.checkpoint_manifest import MANIFEST_NAME, read_checkpoint_manifest

    if is_local_model(record):
        path = Path(record["load_target"]) / "config.json"
        return [path] if path.exists() else []
    _payload, snapshot = read_checkpoint_manifest(
        repo_dir_for_record(HF_CACHE_DIR, record) / MANIFEST_NAME
    )
    path = snapshot / "config.json" if snapshot else None
    return [path] if path and path.exists() else []


# audit: purpose=model.resolve; effects=filesystem; role=internal
def model_family_ids(record: dict) -> list[str]:
    ids: list[str] = []
    for path in snapshot_config_paths(record):
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        candidates = [config]
        text_config = config.get("text_config")
        if isinstance(text_config, dict):
            candidates.append(text_config)
        for candidate in candidates:
            model_type = candidate.get("model_type")
            if isinstance(model_type, str) and model_type not in ids:
                ids.append(model_type)
            for architecture in candidate.get("architectures") or []:
                if isinstance(architecture, str) and architecture not in ids:
                    ids.append(architecture)
    return ids


# audit: purpose=config.read; effects=filesystem; role=internal
def load_model_family(record: dict) -> tuple[str, dict]:
    for family_id in model_family_ids(record):
        for name in (family_id, family_id.lower()):
            path = BENCHMARK_CONFIG_DIR / f"{name}.yaml"
            if path.exists():
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                return family_id, data if isinstance(data, dict) else {}
    return "plain", {}


# audit: purpose=benchmark.run; effects=network; role=internal
def run_completion_benchmark(
    model: str,
    prompts: list[str],
    repetitions: int,
    max_tokens: int,
    concurrent: int = 1,
) -> dict:
    samples = []
    total_seconds = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    latencies = []
    work = [
        (prompt_index, prompt, repetition)
        for prompt_index, prompt in enumerate(prompts)
        for repetition in range(repetitions)
    ]

    # audit: purpose=http.request; effects=network; role=callback
    def run_one(item):
        prompt_index, prompt, repetition = item
        payload, elapsed = send_completion(
            read_control_url(ENV), model, prompt, max_tokens, 0, env=ENV,
        )
        return prompt_index, repetition, payload, elapsed

    started = time.perf_counter()
    with futures.ThreadPoolExecutor(max_workers=concurrent) as executor:
        for prompt_index, repetition, payload, elapsed in executor.map(run_one, work):
            usage = (
                payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
            )
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            samples.append(
                {
                    "prompt_index": prompt_index,
                    "repetition": repetition + 1,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "elapsed_seconds": elapsed,
                }
            )
            total_seconds += elapsed
            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
            latencies.append(elapsed)
    wall_seconds = time.perf_counter() - started
    return {
        "status": "ok",
        "samples": samples,
        "totals": {
            "requests": len(samples),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "seconds": total_seconds,
            "wall_seconds": wall_seconds,
        },
        "prompt_tokens_per_request": {
            "min": min((sample["prompt_tokens"] for sample in samples), default=0),
            "mean": total_prompt_tokens / len(samples) if samples else 0.0,
            "max": max((sample["prompt_tokens"] for sample in samples), default=0),
        },
        "latency_seconds": {
            "mean": total_seconds / len(latencies) if latencies else 0.0,
            "max": max(latencies) if latencies else 0.0,
        },
        "prompt_tokens_per_second": total_prompt_tokens / wall_seconds
        if wall_seconds > 0
        else 0.0,
        "completion_tokens_per_second": total_completion_tokens / wall_seconds
        if wall_seconds > 0
        else 0.0,
    }


# audit: purpose=data.transform; effects=pure; role=internal
def clean_json_numbers(value):
    if (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and not math.isfinite(float(value))
    ):
        return 0
    if isinstance(value, dict):
        return {key: clean_json_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json_numbers(item) for item in value]
    return value


# audit: purpose=request.prepare; effects=pure; role=internal
def clean_lm_eval_payload(payload: dict) -> dict:
    payload = clean_json_numbers(payload)
    if payload.get("echo") is True and payload.get("logprobs") == 1:
        payload["logprobs"] = 0
    return payload


# audit: purpose=data.transform; effects=state; role=internal
def fill_chat_reasoning_content(outputs):
    if not isinstance(outputs, list):
        outputs = [outputs]
    for output in outputs:
        for choice in output.get("choices", []):
            message = choice.get("message") or {}
            if message.get("content") is None:
                message["content"] = (
                    message.get("reasoning") or message.get("reasoning_content") or ""
                )
    return outputs


# audit: purpose=ui.format; effects=pure; role=internal
def report_json(report: dict) -> str:
    return json.dumps(clean_json_numbers(report), indent=2, default=str) + "\n"


# audit: purpose=config.resolve; effects=pure; role=internal
def task_token_policy(ceiling: int | None) -> dict:
    if ceiling is None:
        return {"max_tokens": None, "source": "harness default"}
    return {"max_tokens": ceiling, "source": "CLI ceiling", "ceiling": ceiling}


# audit: purpose=metrics.aggregate; effects=pure; role=internal
def merge_lm_eval_results(results: list[dict]) -> dict:
    merged: dict = {}
    for result in results:
        for key, value in result.items():
            if isinstance(value, dict):
                merged.setdefault(key, {}).update(value)
            elif isinstance(value, list):
                merged.setdefault(key, []).extend(value)
            else:
                merged[key] = value
    return merged


# audit: purpose=errors.handle; effects=pure; role=internal
def dataset_access_url(message: str) -> str | None:
    match = re.search(r"https://huggingface\.co/datasets/\S+", message)
    return match.group(0).rstrip(".,)") if match else None


# audit: purpose=errors.handle; effects=pure; role=internal
def is_missing_dataset_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}"
    return "DatasetNotFoundError" in text or "gated dataset" in text


# audit: purpose=errors.handle; effects=pure; role=internal
def skipped_dataset_task(task: str, exc: BaseException) -> dict:
    text = f"{type(exc).__name__}: {exc}"
    result = {"task": task, "error": text}
    url = dataset_access_url(text)
    if url:
        result["access_url"] = url
        result["access_instruction"] = (
            f"Visit {url}, request access, then authenticate Hugging Face on this machine."
        )
    return result


# audit: purpose=benchmark.evaluate; effects=unknown; role=adapter
def simple_lm_eval(
    evaluator,
    model_name: str,
    model_args: str,
    tasks: list[str],
    limit: int | None,
    family: dict,
    cache_path: Path,
) -> dict:
    benchmark = (
        family.get("benchmark") if isinstance(family.get("benchmark"), dict) else {}
    )
    kwargs = {
        "model": model_name,
        "model_args": model_args,
        "tasks": tasks,
        "batch_size": 1,
        "cache_requests": True,
        "use_cache": str(cache_path),
    }
    for key in ("apply_chat_template", "fewshot_as_multiturn", "system_instruction"):
        if key in benchmark:
            kwargs[key] = benchmark[key]
    if isinstance(benchmark.get("gen_kwargs"), dict):
        kwargs["gen_kwargs"] = benchmark["gen_kwargs"]
    if limit is not None:
        kwargs["limit"] = limit
    return evaluator.simple_evaluate(**kwargs)


# audit: purpose=benchmark.evaluate,patch.apply; effects=filesystem,network,state,terminal,unknown; role=internal
def run_lm_eval(
    model: str,
    tokenizer: str,
    tasks: list[str],
    limit: int | None,
    max_tokens: int | None,
    concurrent: int,
    family_id: str,
    family: dict,
) -> dict:
    evaluator = importlib.import_module("lm_eval.evaluator")
    openai_completions = importlib.import_module("lm_eval.models.openai_completions")
    benchmark = (
        family.get("benchmark") if isinstance(family.get("benchmark"), dict) else {}
    )
    use_chat = bool(benchmark.get("apply_chat_template"))
    api_class = (
        openai_completions.LocalChatCompletion
        if use_chat
        else openai_completions.LocalCompletionsAPI
    )
    original_create_payload = api_class._create_payload

    current_max_tokens = max_tokens

    # audit: purpose=request.prepare; effects=unknown; role=callback
    def create_payload_without_nan(self, *args, **kwargs):
        payload = clean_lm_eval_payload(original_create_payload(self, *args, **kwargs))
        for key in ("max_tokens", "max_completion_tokens"):
            if key in payload and current_max_tokens is not None:
                payload[key] = current_max_tokens
        return payload

    api_class._create_payload = create_payload_without_nan
    if use_chat:
        original_parse_generations = api_class.parse_generations

        # audit: purpose=data.transform; effects=state,unknown; role=callback
        def parse_generations_with_reasoning(outputs, **kwargs):
            return original_parse_generations(
                fill_chat_reasoning_content(outputs), **kwargs
            )

        api_class.parse_generations = staticmethod(parse_generations_with_reasoning)
    try:
        endpoint = "/v1/chat/completions" if use_chat else "/v1/completions"
        cache_path = (
            BENCHMARK_FILES_DIR
            / "lm-eval-cache"
            / f"{model.replace('/', '_')}-{family_id}.sqlite"
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        model_name = "local-chat-completions" if use_chat else "local-completions"
        task_results = []
        skipped_tasks = []
        for task in tasks:
            model_arg_parts = [
                f"model={model}",
                f"tokenizer={tokenizer}",
                f"base_url={read_control_url(ENV)}{endpoint}",
                "tokenized_requests=False",
            ]
            if concurrent > 1:
                model_arg_parts.append(f"num_concurrent={concurrent}")
            model_args = ",".join(model_arg_parts)
            try:
                task_results.append(
                    simple_lm_eval(
                        evaluator,
                        model_name,
                        model_args,
                        [task],
                        limit,
                        family,
                        cache_path,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                if not is_missing_dataset_error(exc):
                    raise
                skipped = skipped_dataset_task(task, exc)
                skipped_tasks.append(skipped)
                print(
                    f"skipping {task}: {skipped['error']}", file=sys.stderr, flush=True
                )
        merged = merge_lm_eval_results(task_results)
        if skipped_tasks:
            merged["skipped_tasks"] = skipped_tasks
        return merged
    finally:
        api_class._create_payload = original_create_payload
        if use_chat:
            api_class.parse_generations = staticmethod(original_parse_generations)


# audit: purpose=errors.handle; effects=pure; role=internal
def error_result(exc: BaseException) -> dict:
    return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


# audit: purpose=path.resolve; effects=pure; role=internal
def benchmark_resume_output(path: Path | None, model: str) -> str:
    output = benchmark_output_path(path, model)
    return f"{output.stem}-resume{output.suffix or '.json'}"


# audit: purpose=process.launch; effects=pure; role=internal
def benchmark_resume_command(
    args: argparse.Namespace, model: str, skipped_tasks: list[dict]
) -> str:
    command = manager_command("benchmark", model)
    if args.skip_speed:
        command.append("--skip-speed")
    if args.skip_quality:
        command.append("--skip-quality")
    command.extend(["--tasks", ",".join(task["task"] for task in skipped_tasks)])
    if args.task_limit is not None:
        command.extend(["--task-limit", str(args.task_limit)])
    if args.concurrent != 1:
        command.extend(["--concurrent", str(args.concurrent)])
    if args.max_new_tokens is not None:
        command.extend(["--max-new-tokens", str(args.max_new_tokens)])
    command.extend(["--output", benchmark_resume_output(args.output, model)])
    command.extend(getattr(args, "load_args", []))
    return shlex.join(command)


# audit: purpose=ui.format; effects=terminal; role=internal
def print_skipped_dataset_summary(
    args: argparse.Namespace, model: str, skipped_tasks: list[dict]
) -> None:
    if not skipped_tasks:
        return
    print("skipped benchmark tasks:", file=sys.stderr)
    for task in skipped_tasks:
        print(f"  {task['task']}: {task['error']}", file=sys.stderr)
        if task.get("access_url"):
            print(f"    request access: {task['access_url']}", file=sys.stderr)
    print(
        "after access is granted, authenticate Hugging Face if needed:", file=sys.stderr
    )
    print("  huggingface-cli login", file=sys.stderr)
    print("complete skipped tasks with:", file=sys.stderr)
    print(f"  {benchmark_resume_command(args, model, skipped_tasks)}", file=sys.stderr)


# audit: purpose=ui.format; effects=pure; role=shared-helper
def prompt_corpus_help() -> str:
    lines = ["prompt corpora:"]
    for name, spec in sorted(BENCHMARK_PROMPT_CORPORA.items()):
        hf_name = (
            spec["path"] if spec["name"] is None else f"{spec['path']}:{spec['name']}"
        )
        lines.append(f"  {name}: {hf_name} [{spec['split']}] - {spec['summary']}")
    lines.append("")
    lines.append("task presets:")
    for name, tasks in sorted(BENCHMARK_TASK_PRESETS.items()):
        lines.append(f"  {name}: {tasks}")
    return "\n".join(lines)


# audit: purpose=path.resolve; effects=pure; role=internal
def benchmark_output_path(path: Path | None, model: str) -> Path:
    if path is None:
        path = Path(f"{model.replace('/', '_')}.json")
    if path.parent == Path("."):
        return BENCHMARK_OUTPUT_DIR / path
    return path


# audit: purpose=lifecycle.manage; effects=process,terminal; role=internal
def load_benchmark_model(name: str, interval: float, load_args: list[str]) -> None:
    completed = subprocess.run(
        manager_command("load", name, "--interval", str(interval), *load_args),
        text=True, check=False,
    )
    if completed.returncode:
        raise RuntimeError(f"load command failed with exit code {completed.returncode}")


# audit: purpose=benchmark.run; effects=filesystem,network,process,state,terminal,unknown; role=internal
def run_benchmark_model(
    args: argparse.Namespace,
    model: str,
    load_args: list[str],
    prompt_source: str,
    prompts: list[str],
    task_source: str,
    tasks: list[str],
) -> int:
    record = load_benchmark_record(model)
    family_id, family = load_model_family(record)
    report = {
        "created_at": time.time(),
        "params": {
            "prompt_source": prompt_source,
            "task_source": task_source,
            "prompt_count": len(prompts),
            "prompt_limit": args.prompt_limit,
            "prompt_min_chars": args.prompt_min_chars,
            "prompt_max_chars": args.prompt_max_chars,
            "tasks": tasks,
            "repetitions": args.repetitions,
            "max_new_tokens": args.max_new_tokens,
            "concurrent": args.concurrent,
            "task_token_policy": {
                task: task_token_policy(args.max_new_tokens) for task in tasks
            },
            "task_limit": args.task_limit,
            "skip_speed": args.skip_speed,
            "model_family": family_id,
            "load_args": load_args,
        },
        "model": benchmark_model_info(record),
        "benchmarks": {"speed": {}, "quality": {}},
    }
    exit_code = 0
    name = record["name"]
    try:
        print(f"loading model: {name}", file=sys.stderr, flush=True)
        load_benchmark_model(name, args.load_interval, load_args)
        report["model"]["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        exit_code = 1
        result = error_result(exc)
        report["model"]["status"] = "error"
        report["model"]["error"] = result["error"]
        report["benchmarks"]["speed"] = result
        report["benchmarks"]["quality"] = result
        print(f"benchmark failed: {result['error']}", file=sys.stderr, flush=True)
    else:
        if args.skip_speed:
            report["benchmarks"]["speed"] = {"status": "skipped"}
        else:
            try:
                print(
                    f"running prompt corpus for model: {name}",
                    file=sys.stderr,
                    flush=True,
                )
                completion_result = run_completion_benchmark(
                    name, prompts, args.repetitions, 1, args.concurrent
                )
                report["benchmarks"]["speed"] = {
                    key: completion_result[key]
                    for key in (
                        "status",
                        "totals",
                        "prompt_tokens_per_request",
                        "latency_seconds",
                        "prompt_tokens_per_second",
                    )
                    if key in completion_result
                }
            except Exception as exc:  # noqa: BLE001
                exit_code = 1
                result = error_result(exc)
                report["benchmarks"]["speed"] = result
                print(
                    f"speed benchmark failed: {result['error']}",
                    file=sys.stderr,
                    flush=True,
                )
        if args.skip_quality:
            report["benchmarks"]["quality"] = {"status": "skipped"}
        else:
            try:
                print(f"running lm_eval for model: {name}", file=sys.stderr, flush=True)
                tokenizer = benchmark_tokenizer_ref(record)
                quality_results = run_lm_eval(
                    name,
                    tokenizer,
                    tasks,
                    args.task_limit,
                    args.max_new_tokens,
                    args.concurrent,
                    family_id,
                    family,
                )
                skipped_tasks = quality_results.get("skipped_tasks", [])
                report["benchmarks"]["quality"] = {
                    "status": "partial" if skipped_tasks else "ok",
                    "results": quality_results,
                }
                print_skipped_dataset_summary(args, name, skipped_tasks)
            except Exception as exc:  # noqa: BLE001
                exit_code = 1
                result = error_result(exc)
                report["benchmarks"]["quality"] = result
                print(
                    f"quality benchmark failed: {result['error']}",
                    file=sys.stderr,
                    flush=True,
                )
    output = report_json(report)
    output_path = benchmark_output_path(args.output, model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output, encoding="utf-8")
    print(f"wrote {output_path}", file=sys.stderr)
    return exit_code


# audit: purpose=benchmark.run; effects=filesystem,network,process,state,terminal,unknown; role=entrypoint
def cmd_benchmark(args: argparse.Namespace) -> int:
    load_args = getattr(args, "load_args", [])
    models = args.models
    check_benchmark_deps(args.skip_quality)
    if len(models) > 1 and args.output:
        raise SystemExit("--output is only supported with one benchmark model")
    if args.repetitions < 1:
        raise SystemExit("--repetitions must be at least 1")
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be at least 1")
    if args.concurrent < 1:
        raise SystemExit("--concurrent must be at least 1")
    if args.prompt_limit < 1:
        raise SystemExit("--prompt-limit must be at least 1")
    if args.prompt_min_chars < 0:
        raise SystemExit("--prompt-min-chars must be at least 0")
    if args.prompt_max_chars < 0:
        raise SystemExit("--prompt-max-chars must be at least 0")
    prompt_source, prompts = resolve_benchmark_prompts(args)
    task_source, tasks = (
        ("skipped", []) if args.skip_quality else resolve_benchmark_tasks(args)
    )
    exit_code = 0
    for model in models:
        exit_code |= run_benchmark_model(
            args, model, load_args, prompt_source, prompts, task_source, tasks
        )
    return exit_code


# audit: purpose=path.resolve; effects=pure; role=internal
def eval_output_dir(tool: str, model: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe_model = model.replace("/", "_").replace(":", "_")
    return EVAL_OUTPUT_DIR / tool / f"{stamp}-{safe_model}"


# audit: purpose=environment.resolve; effects=pure; role=internal
def eval_env(model: str) -> dict[str, str]:
    env = os.environ.copy()
    base = read_control_url(ENV) + "/v1"
    env["OPENAI_API_KEY"] = ENV.get("INFERENCE_MANAGER_PUBLIC_API_KEY") or "dummy"
    env["OPENAI_API_BASE"] = base
    env["OPENAI_BASE_URL"] = base
    env["INFERENCE_MANAGER_MODEL"] = model
    return env


# audit: purpose=process.launch; effects=pure; role=adapter
def livecodebench_command(
    python: Path, model: str, output_dir: Path, args: argparse.Namespace
) -> list[str]:
    command = [
        str(python),
        "-m",
        "lcb_runner.runner.main",
        "--model",
        args.harness_model or model,
        "--scenario",
        args.scenario,
        "--evaluate",
        "--release_version",
        args.release_version,
    ]
    command.extend(["--output_dir", str(output_dir)])
    command.extend(args.tool_args)
    return command


# audit: purpose=process.launch; effects=filesystem; role=adapter
def terminal_bench_command(
    python: Path, model: str, output_dir: Path, args: argparse.Namespace
) -> list[str]:
    tb = python.parent / "tb"
    command = [
        str(tb if tb.exists() else python),
        *([] if tb.exists() else ["-m", "terminal_bench.cli.tb"]),
        "run",
        "--agent",
        args.agent,
        "--model",
        args.harness_model or model,
        "--dataset-name",
        args.dataset_name,
        "--dataset-version",
        args.dataset_version,
        "--n-concurrent",
        str(args.n_concurrent),
    ]
    command.extend(["--output-path", str(output_dir)])
    command.extend(args.tool_args)
    return command


# audit: purpose=benchmark.evaluate; effects=filesystem,process,terminal,unknown; role=internal
def run_eval_model(args: argparse.Namespace, python: Path, model: str) -> int:
    load_benchmark_record(model)
    load_benchmark_model(model, args.load_interval, args.load_args)
    output_dir = eval_output_dir(args.tool, model)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if args.tool == "livecodebench":
        command = livecodebench_command(python, model, output_dir, args)
    elif args.tool == "terminal-bench":
        command = terminal_bench_command(python, model, output_dir, args)
    else:
        raise SystemExit(f"unknown eval tool: {args.tool}")
    print("running: " + " ".join(command), file=sys.stderr, flush=True)
    completed = subprocess.run(command, env=eval_env(model), text=True, check=False)
    return completed.returncode


# audit: purpose=benchmark.evaluate,runtime.install; effects=filesystem,process,state,terminal,unknown; role=entrypoint
def cmd_eval(args: argparse.Namespace) -> int:
    if args.tool_args and args.tool_args[0] == "--":
        args.tool_args = args.tool_args[1:]
    args.load_args = args.load_arg or []
    python = ensure_uv_env(CONFIG_DIR / "tools" / args.tool, EVAL_TOOLS[args.tool], args.tool)
    if args.install_only:
        return 0
    if not args.models:
        raise SystemExit(
            f"eval {args.tool} requires at least one model unless --install-only is set"
        )
    exit_code = 0
    for model in args.models:
        exit_code |= run_eval_model(args, python, model)
    return exit_code
