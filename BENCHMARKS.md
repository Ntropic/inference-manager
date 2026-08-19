# Benchmarks

This file tracks what our benchmark suite means, where the data and eval logic
come from, and which model-family overrides are allowed.

Rule: use the benchmark implementation as the scoring source of truth. The raw
dataset usually provides rows, not the prompt, generation settings, extraction,
or metric.

## Local runner

`vllm-control benchmark` runs `lm-eval[api]` against the local OpenAI-compatible
server and writes JSON under:

```bash
/models/benchmarks/benchmark-results
```

Temporary benchmark files live under:

```bash
/models/benchmarks/benchmark-files
```

Task presets live in `vllm-control` as `BENCHMARK_TASK_PRESETS`.

| Preset | Tasks | Purpose |
| --- | --- | --- |
| `smoke` | `mmlu_pro,ifeval` | quick transport/sanity run |
| `parity` | `mmlu_pro,mmlu_redux_generative,gpqa_diamond_zeroshot,aime25,ifeval` | closest currently local language/reasoning parity set for the target model |

Useful command:

```bash
cd /home/vllm/vllm
./vllm-control benchmark qwen3.6:27b \
  --skip-speed \
  --tasks smoke \
  --task-limit 10 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":0}' \
  --reasoning-parser none
```

The native `--speculative-config` override is a local serving workaround for the current MTP dtype
compile failure. It is not benchmark logic. `--reasoning-parser none` keeps text
in chat `content` instead of splitting it into a reasoning-only field for
scoring.

`--max-new-tokens` is optional. When omitted, each task gets its own output
budget. Passing `--max-new-tokens N` caps every task to `N`; use it only for
debugging or intentionally short smoke runs.

Current token policies. Harness-derived values are used as configured by the
task. Local caps are serving safeguards and must be validated before reporting
headline numbers.

| Task prefix | Output budget | Source class | Notes |
| --- | ---: | --- | --- |
| `aime*` | 32768 | lm-eval harness | `aime25.yaml` sets `generation_kwargs.max_gen_toks: 32768`. Prefer MathArena for AIME26 parity. |
| `ifeval*` | 1280 | lm-eval harness | `ifeval.yaml` sets `generation_kwargs.max_gen_toks: 1280`. |
| `gpqa*` | 8192 | local serving cap | No local official token recipe found yet; validate against the chosen harness/leaderboard recipe before reporting. |
| `mmlu_pro*` | 8192 | local serving cap | MMLU-Pro is generative with extraction; cap prevents tiny defaults while still needing validation. |
| `mmlu_redux*` | 8192 | local serving cap | Same reason as MMLU-Pro. |
| everything else | harness default | harness/default | No cap is injected unless `--max-new-tokens` is passed. |

## Model-family overrides

Only add overrides when the model/serving stack prevents the official task logic
from being applied.

Current Qwen family config: `model-families/qwen3_5.yaml`

| Setting | Value | Why |
| --- | --- | --- |
| `apply_chat_template` | `true` | Qwen3.6 is a chat model; use chat prompts instead of raw completion prompts. |
| `fewshot_as_multiturn` | `false` | Keep lm-eval task formatting stable unless a task explicitly needs multi-turn examples. |
| `temperature` | `1.0` | Matches Qwen3.6 published language/agent eval notes where given. |
| `top_p` | `0.95` | Matches Qwen3.6 published eval notes where given. |
| `top_k` | `20` | Matches Qwen3.6 Terminal-Bench notes; used globally for Qwen family consistency. |
| `min_p` | `0.0` | Explicit no-op sampling floor. |

Do not add task-specific prompt hacks unless the official harness cannot score
valid model answers. If needed, document the exact task, official rule, and the
smallest compatibility change.

## Supported lm-eval tasks

These are installed in `benchmark-files/venv-benchmark` and runnable through
`vllm-control benchmark`.

| Benchmark | Local task | Dataset/source | Eval kit | Eval logic | Overrides |
| --- | --- | --- | --- | --- | --- |
| MMLU-Pro | `mmlu_pro` | TIGER-AI-Lab MMLU-Pro, also exposed through lm-eval | `lm-eval` task | Generative multiple choice; prompt asks for a final option; extractor scores exact answer. | Qwen chat template/sampling only. |
| MMLU-Redux | `mmlu_redux_generative` | Edinburgh DAWG / MMLU-Redux | `lm-eval` task | Generative MMLU variant with corrected/reannotated answers; exact extraction. | Qwen chat template/sampling only. |
| GPQA Diamond | `gpqa_diamond_zeroshot` | `Idavidrein/gpqa` gated HF dataset / GPQA repo | `lm-eval` task | Multiple choice; GPQA Diamond subset; exact option scoring. | Requires HF access to gated dataset. |
| AIME | `aime25` | lm-eval AIME task; for Qwen parity prefer MathArena AIME 2026 | `lm-eval` task | Generates numeric answer; exact extracted final answer. | Not good as smoke for Qwen: model can reason correctly but fail to emit extractor-friendly final answer. Prefer official MathArena for AIME26. |
| IFEval | `ifeval` | IFEval dataset/task in lm-eval | `lm-eval` task | Generates responses and checks instruction constraints programmatically. | Qwen chat template/sampling only. |
| GSM8K | `gsm8k` | GSM8K | `lm-eval` task | Grade-school math; exact answer extraction. | Legacy regression only; not Qwen3.6 parity target. |
| HellaSwag | `hellaswag` | HellaSwag | `lm-eval` task | Multiple-choice continuation likelihood. | Legacy regression only. |
| ARC Easy / Challenge | `arc_easy`, `arc_challenge` | AI2 ARC | `lm-eval` task | Multiple-choice accuracy. | Legacy regression only. |
| WinoGrande | `winogrande` | WinoGrande | `lm-eval` task | Multiple-choice/coreference accuracy. | Legacy regression only. |
| TruthfulQA MC1 | `truthfulqa_mc1` | TruthfulQA | `lm-eval` task | Multiple-choice truthfulness score. | Legacy regression only. |

## External harnesses

These should not be reimplemented in `lm-eval`; use their official harnesses.

| Benchmark | Qwen3.6 parity? | Dataset/source | Eval kit | Package/install shape | Local status | Overrides |
| --- | --- | --- | --- | --- | --- | --- |
| Terminal-Bench 2.0 | yes | Terminal-Bench tasks | Terminal-Bench / Harbor Terminus harness | `pip install terminal-bench` or `uv tool install terminal-bench`; CLI is `tb` | `benchmark-files/venv-terminal-bench` when installed | Qwen card recipe: temp 1.0, top_p 0.95, top_k 20, max_tokens 80K, 256K ctx, avg 5 runs. |
| LiveCodeBench v6 | yes | LiveCodeBench contest problems | LiveCodeBench repo | source install with `uv pip install -e .`; local wrapper expects `lcb_runner` | `benchmark-files/venv-livecodebench` when installed | Fix harness install/path before scoring. |
| SWE-bench Verified / Pro / Multilingual | yes | SWE-bench issue/PR datasets | SWE-bench harness | source install with `pip install -e .`; Docker required for reproducible eval | not wired locally | Needs agent scaffold, not plain chat. Qwen card used internal bash + file-edit tools, temp 1.0, top_p 0.95, 200K context. |
| HLE | yes | `cais/hle` / Center for AI Safety HLE | HLE repo | source repo with `pip install -r requirements.txt`; OpenAI-compatible eval | not wired locally | HLE guidance: at least 8192 completion tokens for reasoning models; temp defaults to 0 in their simple eval. |
| AIME 2026 / HMMT Feb/Nov | yes | MathArena competition configs / HF MathArena datasets | MathArena | source repo; `uv` project or editable pip install | not wired locally | Prefer MathArena over lm-eval AIME for Qwen parity; it has final-answer configs for AIME 2026 and HMMT Feb 2026. |

## Qwen3.6 parity targets

Qwen reports the following language/coding-agent targets for Qwen3.6-27B:

| Target | Best local path |
| --- | --- |
| MMLU-Pro | `lm-eval` via `mmlu_pro` |
| MMLU-Redux | `lm-eval` via `mmlu_redux_generative` |
| GPQA Diamond | `lm-eval` via `gpqa_diamond_zeroshot`, after HF access |
| HLE | add HLE official repo |
| LiveCodeBench v6 | fix LiveCodeBench local env |
| AIME26 | add MathArena |
| HMMT Feb/Nov/Feb26 | add MathArena |
| SWE-bench Verified/Pro/Multilingual | add SWE-bench harness plus an agent scaffold |
| Terminal-Bench 2.0 | use Terminal-Bench CLI, update dataset/version to 2.0-compatible run |

## Sources

- Qwen3.6-27B model card and benchmark notes: https://huggingface.co/Qwen/Qwen3.6-27B
- lm-evaluation-harness: https://github.com/EleutherAI/lm-evaluation-harness
- MMLU-Pro: https://github.com/TIGER-AI-Lab/MMLU-Pro
- GPQA: https://github.com/idavidrein/gpqa
- MMLU-Redux: https://github.com/aryopg/mmlu-redux
- IFEval task: https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/ifeval
- AIME lm-eval task: https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/aime
- MathArena: https://github.com/eth-sri/matharena
- LiveCodeBench: https://github.com/LiveCodeBench/LiveCodeBench
- SWE-bench: https://github.com/SWE-bench/SWE-bench
- Terminal-Bench: https://github.com/harbor-framework/terminal-bench
- HLE: https://github.com/centerforaisafety/hle
