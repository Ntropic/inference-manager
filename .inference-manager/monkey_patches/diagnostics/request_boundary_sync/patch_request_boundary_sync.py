"""One-shot request-2 boundary synchronization; diagnostic, not a bugfix."""
from functools import wraps
import inspect

TARGET_PACKAGES = {'vllm': '0.32.0'}
PATCH_VERSION = '1'
APPLY_LAST = True


# audit: purpose=patch.transform; effects=unknown; role=internal
def wrap_execute(original, sync):
    signature = inspect.signature(original)
    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original)
    def run(self, scheduler_output, *args, **kwargs):
        bound = signature.bind(self, scheduler_output, *args, **kwargs)
        if not bound.arguments.get('dummy_run', False):
            seen = getattr(self, '_im_boundary_seen', set())
            new = {req.req_id for req in scheduler_output.scheduled_new_reqs} - seen
            if new and seen and not getattr(self, '_im_boundary_synced', False):
                print('[request-boundary-sync] before request 2: synchronizing', flush=True)
                sync()
                self._im_boundary_synced = True
                print('[request-boundary-sync] complete', flush=True)
            self._im_boundary_seen = seen | new
        return original(self, scheduler_output, *args, **kwargs)
    return run


# audit: purpose=patch.transform; effects=state; role=entrypoint
def apply():
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    if getattr(GPUModelRunner, '_im_boundary_installed', False):
        return
    GPUModelRunner.execute_model = wrap_execute(GPUModelRunner.execute_model, torch.cuda.synchronize)
    GPUModelRunner._im_boundary_installed = True
    print('[request-boundary-sync] installed; one sync before second new request', flush=True)
