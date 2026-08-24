# Native vLLM Runtime

The control daemon and its packaged vLLM child run directly on the host under
one systemd user service. The runtime does not use a custom vLLM image,
Compose, or the sibling source checkout.

```mermaid
flowchart LR
    client[OpenAI-compatible client] -->|0.0.0.0:8000| control[systemd user service<br/>control daemon]
    control -->|/v1/*| backend[vLLM 0.27.1 child<br/>.venv-pr45005<br/>127.0.0.1:8001]
    config[.config/models.yaml<br/>default_model<br/>benchmarks/<br/>monkey-patches/] -->|configures| control
    config -->|selected patches| backend
    control -->|starts and reloads| backend
    control -->|writes| status[run/backend-status.json]
    backend --> models[/models/models]
    backend --> pruned[/models/pruned]
```

## Process Ownership

- `vllm-control.service` runs `python -m control.app`.
- `control.app` launches and supervises the packaged `vllm serve` command.
- `control/start_vllm.py` contains launch, cleanup, logging, and status helpers.
- A model switch replaces the `vllm serve` child without restarting the service.
- A service restart loads `default_model` from the current `models.yaml`.

## Ports

- `0.0.0.0:8000`: local-network OpenAI-compatible and control API
- `127.0.0.1:8001`: internal vLLM backend

## Commands

```bash
systemctl --user status vllm-control --no-pager
journalctl --user -u vllm-control -f

./vllm-control current
./vllm-control load <model>
./vllm-control unload
./vllm-control crash-watch
./vllm-control crash-logs
```

Run `crash-watch` before a failure test. It keeps only five seconds before a
detected engine failure and three seconds after it, then runs the kernel
capture as root through `su`. Repeated and numeric-variant lines are compacted into
one file in `run/crash-logs/`; the CLI never reads or stores a password. Change
the window with `--before` and `--after`. `su` handles the root-password prompt
itself, retrying up to three times on failure.

`crash-logs` remains available for collecting a historical kernel-only window,
including after reboot with `--boot -1`.

CUDA diagnostics are an explicit, temporary model load and never apply at boot.
After a successful load, the same command starts the bounded crash watcher and
remains attached until it saves a crash bundle or you press Ctrl-C:

```bash
./vllm-control load qwen3.8:27b-pruned --debug-cuda
./vllm-control load qwen3.8:27b-pruned --sanitize-cuda
./vllm-control load qwen3.8:27b-pruned --sanitize-cuda \
  --sanitize-kernel triton_red_fused__to_copy_add_fused_add_rms_norm_3
```

`--sanitize-cuda` runs backend processes under Compute Sanitizer memcheck
without `CUDA_LAUNCH_BLOCKING`. Repeat `--sanitize-kernel SUBSTRING` to check
only matching CUDA kernels; without a filter, every kernel is checked. CUDA
API and allocation tracking still wraps the whole process, so even a filtered
run loads slower than normal. Avoid broad filters such as `cutlass`. It overwrites
`run/compute-sanitizer.log` on each run and caps output at 100 error reports;
it does not log successful CUDA calls. The attached crash watcher still retains
only five seconds before and three seconds after failure.

Do not run the legacy Compose stack alongside this service because it uses
the same public port.
