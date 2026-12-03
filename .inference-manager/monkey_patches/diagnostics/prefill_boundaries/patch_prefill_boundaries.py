"""Local diagnostic with optional bounded, operation-level failure capture."""
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path

TARGET_PACKAGES = {"vllm": "0.32.0", "flashinfer-python": "0.7.0.post1"}
PATCH_VERSION = "5"
APPLY_LAST = True
_ACTIVE = ContextVar("prefill_boundaries", default=None)


# audit: purpose=patch.transform; effects=unknown; role=internal
def capture_arguments(args, factory, limit=2 * 1024**3):
    """Copy only referenced storage spans, retaining strides and shared aliases."""
    import torch
    groups, descriptions = {}, []
    for index, value in enumerate(args):
        if isinstance(value, torch.Tensor):
            if any(s < 0 for s in value.stride()):
                raise ValueError('negative snapshot stride')
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            start = value.storage_offset() * value.element_size()
            span = ((1 + sum((n - 1) * s for n, s in zip(value.shape, value.stride())))
                    * value.element_size()) if value.numel() else 0
            if start + span > storage.nbytes():
                raise ValueError('snapshot view exceeds storage')
            group = groups.setdefault(key, {'storage': storage, 'start': start,
                'end': start + span, 'device': value.device, 'id': len(groups)})
            group['start'] = min(group['start'], start)
            group['end'] = max(group['end'], start + span)
            descriptions.append({'tensor': group['id'], 'offset': start,
                'shape': tuple(value.shape), 'stride': tuple(value.stride()), 'dtype': value.dtype})
        elif index == 2:
            descriptions.append(None if value is None else [int(v) for v in value])
        elif value is None or type(value) in (bool, int, float, str):
            descriptions.append(value)
        else:
            raise TypeError(f'unsupported snapshot argument {index}: {type(value)}')
    size = sum(g['end'] - g['start'] for g in groups.values())
    if size > limit:
        raise ValueError(f'snapshot needs {size} bytes, exceeds cap {limit}')
    buffers = []
    for group in groups.values():
        raw = torch.empty(0, dtype=torch.uint8, device=group['device']).set_(
            group['storage'], group['start'], (group['end'] - group['start'],), (1,))
        buffers.append({'data': raw.cpu().clone() if raw.device.type == 'cpu' else raw.cpu(),
                        'device': group['device'].type, 'start': group['start']})
    return {'format': 1, 'factory': factory, 'args': descriptions,
            'buffers': buffers, 'bytes': size, 'context': _ACTIVE.get()}


# audit: purpose=patch.transform; effects=unknown; role=internal
def restore_arguments(snapshot):
    import torch
    buffers = [b['data'].to(b['device']) for b in snapshot['buffers']]
    result = []
    for value in snapshot['args']:
        if isinstance(value, dict) and 'tensor' in value:
            index = value['tensor']
            itemsize = torch.empty((), dtype=value['dtype']).element_size()
            offset = value['offset'] - snapshot['buffers'][index]['start']
            result.append(torch.empty(0, dtype=value['dtype'], device=buffers[index].device).set_(
                buffers[index].untyped_storage(), offset // itemsize,
                value['shape'], value['stride']))
        else:
            result.append(value)
    return result


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def save_snapshot(snapshot, destination, error=None):
    import torch
    destination = Path(destination)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    snapshot['error'] = error
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'wb') as output:
        torch.save(snapshot, output)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, destination)
    print('[prefill-snapshot] ' + json.dumps({'path': str(destination),
          'bytes': snapshot['bytes'], 'error': error}), flush=True)


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def wrap_counted_prefill(original, calibration):
    """Measure real CUDA launches once; verify replay call geometry before arming."""
    ready = Path(str(calibration) + '.ready')
    expected = json.loads(ready.read_text()) if ready.exists() else None
    calls = []

    # audit: purpose=patch.transform; effects=filesystem,state; role=internal
    @wraps(original)
    def run(self, q, *args, **kwargs):
        signature = [list(q.shape), str(q.dtype), str(self._backend)]
        if expected is not None:
            index = len(calls)
            if _ACTIVE.get() is None:
                if index >= len(expected['calls']) or signature != expected['calls'][index]:
                    raise RuntimeError('sanitizer calibration differs before request 2')
                calls.append(signature)
            elif len(calls) != len(expected['calls']):
                raise RuntimeError('sanitizer skip boundary not reached')
            return original(self, q, *args, **kwargs)
        import torch
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            result = original(self, q, *args, **kwargs)
        count = sum('BatchPrefillWithPagedKVCacheKernel' in event.name
                    and event.device_type == torch.autograd.DeviceType.CUDA
                    for event in prof.events())
        if count != 1:
            raise RuntimeError(f'expected one paged-prefill launch per call, measured {count}')
        calls.append(signature)
        calibration.write_text(json.dumps({'launches': len(calls), 'calls': calls}))
        return result
    return run


# audit: purpose=patch.transform; effects=pure; role=internal
def validate_pages(qptr, kptr, indices, tails, tokens, pages, page_size):
    if len(qptr) != len(kptr) or len(tails) + 1 != len(kptr):
        raise ValueError('prefill pointer lengths disagree')
    for name, ptr in (('query', qptr), ('KV', kptr)):
        if not ptr or ptr[0] != 0 or any(a > b for a, b in zip(ptr, ptr[1:])):
            raise ValueError(f'invalid {name} pointer offsets')
    if qptr[-1] != tokens or kptr[-1] > len(indices):
        raise ValueError('prefill pointer exceeds input capacity')
    used = indices[:kptr[-1]]
    if any(i < 0 or i >= pages for i in used):
        raise ValueError('KV page index out of range')
    if any(t < 0 or t > page_size for t in tails):
        raise ValueError('last-page length out of range')
    return {'query_offsets': qptr, 'kv_offsets': kptr,
            'page_min': min(used, default=None), 'page_max': max(used, default=None),
            'page_count': pages, 'last_page_lengths': tails, 'page_size': page_size}


# audit: purpose=patch.transform; effects=pure; role=internal
def tensor_view(t):
    storage = t.untyped_storage()
    begin = t.data_ptr()
    span = (1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))) * t.element_size() if t.numel() else 0
    if any(s < 0 for s in t.stride()) or begin < storage.data_ptr() or begin + span > storage.data_ptr() + storage.nbytes():
        raise ValueError('tensor view exceeds storage')
    return {'shape': list(t.shape), 'stride': list(t.stride()), 'dtype': str(t.dtype),
            'address': hex(begin), 'span_bytes': span, 'storage_bytes': storage.nbytes()}


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def wrap_paged_run(original, sync, factory=None):
    # audit: purpose=patch.transform; effects=filesystem,state; role=internal
    @wraps(original)
    def run(*args, **kwargs):
        if _ACTIVE.get() is None:
            return original(*args, **kwargs)
        import torch
        checkpoint('paged_run_validation', 'before-sync', sync)
        # FlashInfer 0.7.0.post1 paged_run positional ABI.
        q, k, v, qptr, kptr, indices, tails, out = args[3:11]
        views = {name: tensor_view(t) for name, t in
                 (('query', q), ('key', k), ('value', v), ('output', out),
                  ('float_workspace', args[0]), ('int_workspace', args[1]))}
        if k.shape != v.shape or k.device != q.device or out.device != q.device:
            raise ValueError('prefill tensor geometry/device mismatch')
        for t in (qptr, kptr, indices, tails):
            tensor_view(t)
            if t.dtype not in (torch.int32, torch.int64) or t.ndim != 1:
                raise ValueError('invalid prefill index tensor')
        # TensorLayout NHD=0, HND=1.
        page_size = k.shape[1 if int(args[13]) == 0 else 2]
        pages = validate_pages(qptr.cpu().tolist(), kptr.cpu().tolist(),
                               indices.cpu().tolist(), tails.cpu().tolist(),
                               q.shape[0], k.shape[0], page_size)
        finite = bool(torch.isfinite(q).all().item())
        print('[prefill-inputs] ' + json.dumps({**_ACTIVE.get(), 'views': views,
              'pages': pages, 'query_finite': finite,
              'plan_info': None if args[2] is None else [int(v) for v in args[2]]}), flush=True)
        if not finite:
            raise ValueError('nonfinite prefill query before kernel launch')
        destination = os.environ.get('INFERENCE_MANAGER_PREFILL_SNAPSHOT')
        capture = None
        if destination and max(_ACTIVE.get().get('computed_tokens', [0]), default=0) >= 32768:
            if factory is None or kwargs:
                raise RuntimeError('cannot capture unrecognized paged-run factory/ABI')
            capture = capture_arguments(args, factory)
        try:
            result = wrap_operation(original, 'flashinfer_paged_run', sync)(*args, **kwargs)
        except Exception as exc:
            if capture is not None:
                save_snapshot(capture, destination, str(exc))
            raise
        if capture is not None and not Path(destination).exists():
            save_snapshot(capture, destination)
        return result
    return run


# audit: purpose=patch.transform; effects=unknown; role=internal
def wrap_prefill(original, sync):
    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original)
    def run(self, *args, **kwargs):
        if _ACTIVE.get() is not None:
            module = self._cached_module
            if not getattr(module, '_boundary_wrapped', False):
                module.paged_run = wrap_paged_run(module.paged_run, sync,
                                                getattr(module, '_snapshot_factory', None))
                module._boundary_wrapped = True
        return wrap_operation(original, 'flashinfer_prefill_run', sync)(self, *args, **kwargs)
    return run


# audit: purpose=patch.transform; effects=pure; role=internal
def is_prefill(scheduler):
    return bool(scheduler.scheduled_new_reqs) or any(
        n == 0 for n in scheduler.scheduled_cached_reqs.num_output_tokens
    )


# audit: purpose=patch.transform; effects=pure; role=internal
def checkpoint(label, phase, sync):
    context = _ACTIVE.get()
    if context is None:
        return
    print('[prefill-boundary] ' + json.dumps({**context, 'operation': label,
          'phase': phase, 'pid': os.getpid()}), flush=True)
    sync()


# audit: purpose=patch.transform; effects=unknown; role=internal
def wrap_operation(original, label, sync):
    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original)
    def run(*args, **kwargs):
        if _ACTIVE.get() is None:
            return original(*args, **kwargs)
        layer = getattr(args[0], 'prefix', None) if args else None
        name = label + (f' [{layer}]' if isinstance(layer, str) else '')
        checkpoint(name, 'before-sync', sync)
        checkpoint(name, 'enter', lambda: None)
        result = original(*args, **kwargs)
        checkpoint(name, 'after-sync', sync)
        checkpoint(name, 'complete', lambda: None)
        return result
    return run


# audit: purpose=patch.transform; effects=unknown; role=internal
def wrap_execute(original, marker, sync):
    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original)
    def run(self, scheduler_output, *args, **kwargs):
        if not marker.exists() or not is_prefill(scheduler_output):
            return original(self, scheduler_output, *args, **kwargs)
        context = {
            'requests': list(scheduler_output.num_scheduled_tokens),
            'scheduled_tokens': scheduler_output.total_num_scheduled_tokens,
            'computed_tokens': list(scheduler_output.scheduled_cached_reqs.num_computed_tokens),
        }
        token = _ACTIVE.set(context)
        try:
            return wrap_operation(original, 'execute_model', sync)(self, scheduler_output, *args, **kwargs)
        finally:
            _ACTIVE.reset(token)
    return run


# audit: purpose=patch.transform; effects=filesystem,state; role=entrypoint
def apply():
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.utils import KVBlockZeroer
    from vllm.v1.attention.backends.flashinfer import FlashInferMetadataBuilder, FlashInferImpl
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
    import flashinfer.prefill as prefill

    if getattr(GPUModelRunner, '_prefill_boundaries_installed', False):
        return
    marker = Path(os.environ['INFERENCE_MANAGER_PREFILL_BOUNDARY_MARKER'])
    sync = torch.cuda.synchronize
    if os.environ.get('INFERENCE_MANAGER_PREFILL_SNAPSHOT'):
        original_factory = prefill.get_batch_prefill_module
        # audit: purpose=patch.transform; effects=unknown; role=internal
        @wraps(original_factory)
        def capture_factory(*args):
            module = original_factory(*args)
            module._snapshot_factory = args
            return module
        prefill.get_batch_prefill_module = capture_factory
    GPUModelRunner.execute_model = wrap_execute(GPUModelRunner.execute_model, marker, sync)
    BatchPrefillWithPagedKVCacheWrapper.run = wrap_prefill(BatchPrefillWithPagedKVCacheWrapper.run, sync)
    if calibration := os.environ.get('INFERENCE_MANAGER_PREFILL_CALIBRATION'):
        BatchPrefillWithPagedKVCacheWrapper.run = wrap_counted_prefill(
            BatchPrefillWithPagedKVCacheWrapper.run, Path(calibration))
    for owner, name, label in (
        (KVBlockZeroer, 'zero_block_ids', 'cache_zero'),
        (FlashInferMetadataBuilder, 'build', 'attention_plan'),
        (FlashInferImpl, 'forward', 'attention_forward'),
        (gdn.QwenGatedDeltaNetAttention, '_forward_core', 'gdn_core'),
        (gdn, 'fi_chunk_gated_delta_rule', 'gdn_prefill_kernel'),
    ):
        setattr(owner, name, wrap_operation(getattr(owner, name), label, sync))
    GPUModelRunner._prefill_boundaries_installed = True
    print('[prefill-boundary] installed; inactive until marker exists: ' + str(marker), flush=True)
