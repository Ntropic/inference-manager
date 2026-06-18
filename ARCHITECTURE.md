# Native vLLM Runtime

vLLM runs on host from `.venv-runtime`. Control/proxy stays in Podman.
The user service exposes the runtime venv CUDA toolkit so FlashInfer JIT can find `nvcc`.

```mermaid
flowchart LR
    client[Client] -->|OpenAI API + control| proxy[vllm-proxy container<br/>127.0.0.1:8000]
    proxy -->|writes| runtime_env[.env.vllm-runtime]
    runtime_env -->|polls| supervisor[systemd --user<br/>vllm-runtime.service]
    supervisor -->|starts/stops| backend[native vllm serve<br/>127.0.0.1:8001]
    proxy -->|/v1/*| backend
    supervisor -->|writes| status[run/backend-status.json]
    proxy -->|reads| status
    backend --> cache[hf-cache]
    backend --> pruned[pruned-models]
```

## Commands

```bash
# install unit
mkdir -p ~/.config/systemd/user
ln -sf /home/vllm/vllm/systemd/vllm-runtime.service ~/.config/systemd/user/vllm-runtime.service
systemctl --user daemon-reload

# runtime + proxy
./vllm-proxy up
./vllm-proxy down
./vllm-proxy logs
./vllm-proxy proxy-logs
./vllm-proxy status

# runtime only
systemctl --user start vllm-runtime
systemctl --user stop vllm-runtime
systemctl --user status vllm-runtime --no-pager
journalctl --user -u vllm-runtime -f

# control
./vllm-control current
./vllm-control unload
./vllm-control load <model>
```

Do not start `vllm-runtime` unless current `.env.vllm-runtime` target is safe to load.
