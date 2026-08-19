# Native vLLM Runtime

Both the packaged vLLM backend and the control proxy run directly on the host
as systemd user services. The runtime does not use a custom vLLM image,
Compose, or the sibling source checkout.

```mermaid
flowchart LR
    client[OpenAI-compatible client] -->|0.0.0.0:8000| proxy[systemd user service<br/>control proxy]
    proxy -->|/v1/*| backend[vLLM 0.27.1<br/>.venv-pr45005<br/>127.0.0.1:8001]
    proxy -->|writes| runtime_env[.env.vllm-runtime]
    runtime_env -->|watched by| supervisor[systemd user service<br/>runtime supervisor]
    supervisor -->|starts and reloads| backend
    supervisor -->|writes| status[run/backend-status.json]
    proxy -->|reads| status
    backend --> models[/models/models]
    backend --> pruned[/models/pruned]
```

## Process Ownership

- `vllm-control-proxy.service` runs `python -m control.app`.
- `vllm-runtime.service` runs `control/start_vllm.py`.
- `start_vllm.py` launches and supervises the packaged `vllm serve` command.
- A model switch restarts the `vllm serve` child, not either systemd service.
- A proxy restart does not affect the loaded model.

## Ports

- `0.0.0.0:8000`: local-network OpenAI-compatible and control API
- `127.0.0.1:8001`: internal vLLM backend

## Commands

```bash
systemctl --user status vllm-runtime vllm-control-proxy --no-pager
journalctl --user -u vllm-runtime -f
journalctl --user -u vllm-control-proxy -f

./vllm-control current
./vllm-control load <model>
./vllm-control unload
```

Do not run the legacy Compose stack alongside these services because it uses
the same ports and runtime files.
