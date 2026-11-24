"""Restore shape-safe NVFP4 FA2 split-KV planning on SM120.

(FlashInfer) PR #4993, commit 3baba26f41ac6fec30cbe20dc525954123e4f4a0:
https://github.com/flashinfer-ai/flashinfer/pull/4993
Adapted to the 0.7 device-aware predicate. Symmetric heads <=256 may split;
asymmetric, wider and unknown shapes retain the release guard. Explicit caller
disable_split_kv=True still wins. No graph, cache-writer or routing changes.
"""

from inspect import unwrap
import logging
import os

from ..._rewrite import rewrite_function

TARGET_PACKAGES = {"vllm": "0.34.0rc1.dev1205+g8d5e012ab", "flashinfer-python": "0.7.4"}
PATCH_VERSION = "4"
_SPLIT_KV_MARKER = '_inference_manager_nvfp4_split_kv_shape_scope'


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=internal
def _patch_split_kv(module, platform):
    if getattr(module, _SPLIT_KV_MARKER, False):
        return False
    original_gate = module._nvfp4_kv_requires_disabled_split_kv

    # audit: purpose=patch.apply; effects=unknown; role=internal
    def requires_guard(kv_data_type, device, head_dim_qk=None, head_dim_vo=None):
        if not original_gate(kv_data_type, device):
            return False
        if not platform.is_device_capability_family(120):
            return True  # Preserve release behavior outside SM120.
        if head_dim_qk is None:
            return True
        head_dim_vo = head_dim_qk if head_dim_vo is None else head_dim_vo
        return head_dim_qk != head_dim_vo or not 0 < head_dim_qk <= 256

    # Validate both planners before publishing either; retain dtype normalization,
    # the caller's explicit disable option, and the legacy begin_forward aliases.
    plans = []
    for cls in (module.BatchPrefillWithPagedKVCacheWrapper,
                module.BatchPrefillWithRaggedKVCacheWrapper):
        if cls.begin_forward is not cls.plan:
            raise RuntimeError('NVFP4 split-KV backport requires the original plan alias')
        plan = rewrite_function(cls.plan, [(
            '_nvfp4_kv_requires_disabled_split_kv(\n'
            '                kv_data_type, self.device\n'
            '            )',
            '_inference_manager_nvfp4_split_kv_guard(\n'
            '                kv_data_type, self.device, head_dim_qk, head_dim_vo\n'
            '            )',
        )], name='nvfp4_split_kv', unwrap=True)
        unwrap(plan).__globals__['_inference_manager_nvfp4_split_kv_guard'] = requires_guard
        plans.append((cls, plan))
    for cls, plan in plans:
        cls.plan = cls.begin_forward = plan
    setattr(module, _SPLIT_KV_MARKER, True)
    return True


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=callback
def apply():
    if os.environ.get('INFERENCE_MANAGER_DISABLE_NVFP4_SPLIT_KV') == '1':
        logging.getLogger(__name__).info('NVFP4 split-KV override disabled; retaining FlashInfer release guard')
        return
    import flashinfer.prefill as prefill
    from vllm.platforms import current_platform

    if _patch_split_kv(prefill, current_platform):
        logging.getLogger(__name__).info(
            'NVFP4 split-KV shape override installed: SM120 FA2 symmetric heads <=256; '
            'explicit disable and unsafe-shape guards retained'
        )
