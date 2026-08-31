# Profiling and benchmarks

This repository ships two supported measurement paths and two experimental
external-harness adapters. Results describe this host, model, config, and
software pin—not a portable model score.

## Profiler

`llm-control profile` builds a matrix of backend launch options, loads each
case, and sends sequential prefill/decode requests:

```bash
llm-control profile qwen3.8:27b \
  --measure kv-gib kv-tokens gpu-gib acceptance \
  --pp 512 2048 \
  --tg 128 \
  --concurrent 1 4 \
  --attention-backend FLASHINFER TRITON_ATTN \
  --speculative-config '{"method":"mtp","num_speculative_tokens":0}' \
                       '{"method":"mtp","num_speculative_tokens":2}' \
  --runs 5
```

Backend options form table rows; requested measurements and concurrencies form
columns. Unspecified backend options retain their `models.yaml` values. Failed
measurements render as dashes, with details in the exceptions artifact. Use
`gpu-gib` for live used/total GPU memory after the row's requests. Use
concurrent throughput cells as `aggregate (per-request×concurrency)`;
`acceptance` reports average accepted speculative tokens per draft round. Use
`--format tsv` to replace the default Markdown table. The profiler
automatically moves `speculative-config` and `gpu-memory-utilization` to the
end of the matrix and prunes higher values in a failed branch. Results default under
`LLM_CONTROL_PROFILE_ROOT`; `--no-save` prints a throwaway run and
`--resume` continues an existing result set.

The model active before profiling is restored after success, failure, or
Ctrl-C. If the service was unloaded, it is unloaded again.

## Built-in benchmark

`llm-control benchmark` loads each requested model, runs a streamed Hugging Face
prompt corpus for speed, then runs `lm-eval` quality tasks:

```bash
llm-control benchmark qwen3.8:27b \
  --tasks smoke \
  --task-limit 10 \
  --concurrent 1
```

Dependencies are installed lazily into the managed environment. Reports are
JSON under the configured benchmark result directory; use `--output` for one
model. `--skip-speed` and `--skip-quality` select one half. `--max-new-tokens`
is an explicit ceiling; when omitted, each harness task keeps its own policy.

Presets:

| Name | Tasks | Use |
| --- | --- | --- |
| `smoke` | `mmlu_pro,ifeval` | Transport and scoring sanity |
| `parity` | `mmlu_pro,mmlu_redux_generative,gpqa_diamond_zeroshot,aime25,ifeval` | Broader local reasoning/language comparison |

Family-specific benchmark settings live in the selected config directory's
`benchmarks/`. They may select chat-template and sampling behavior; they must
not replace official task prompts, extraction, or metrics. Gated datasets still
require Hugging Face access.

Speed reports include request count, prompt tokens, wall time, latency, and
aggregate prompt-token throughput. Quality reports preserve the `lm-eval`
payload and identify skipped datasets. Compare runs only when model target,
launch args, corpus/tasks, concurrency, and dependency pins match.

## Experimental external evals

These adapters install pinned harnesses lazily and forward unknown arguments.
They are integration conveniences, not validated parity recipes:

```bash
llm-control eval livecodebench qwen3.8:27b -- --help
llm-control eval terminal-bench qwen3.8:27b -- --help
```

- **LiveCodeBench** runs the pinned immutable LiveCodeBench commit through
  `lcb_runner`. Dataset availability, code execution isolation, and upstream
  scorer behavior remain harness responsibilities.
- **Terminal-Bench** runs the pinned Terminal-Bench version through `tb`.
  Container/runtime setup, agent choice, task version, and repeated-run policy
  remain harness responsibilities.

Do not present experimental adapter output as comparable until the exact harness
commit/package version, dataset release, tool arguments, model config, and run
count are recorded with the result.

Upstream scoring references:

- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
- [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench)
- [Terminal-Bench](https://github.com/harbor-framework/terminal-bench)
