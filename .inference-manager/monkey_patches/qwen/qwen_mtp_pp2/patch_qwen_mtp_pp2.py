"""Experimental synchronous Qwen MTP on a PP2 target.

This is the small useful subset of branch ``c033bb797``: keep the draft on
the last target rank (draft PP1), make it behave as both its first and last
rank, and declare the wrapper PP-capable.  It deliberately omits the branch's
async transport, token rewriting, debug code, and quantized PP embedding.

This host cannot exercise PP2, so the patch is opt-in and fail-closed to the
single reviewed shape: PP2/TP1/MTP2 with synchronous scheduling and layer
partition ``38,26``.
"""

from __future__ import annotations

import os
from functools import partial, wraps

from ..._rewrite import rewrite_function


NAME = "qwen_mtp_pp2"
_rewrite = partial(rewrite_function, name=NAME)
PATCH_VERSION = "1"
TARGET_PACKAGES = {"vllm": "0.28.0"}
_MARKER = "_inference_manager_qwen_mtp_pp2"
_PARTITION = "38,26"


# audit: purpose=config.validate; effects=pure; role=internal
def _require_partition(environ=os.environ) -> None:
    found = environ.get("VLLM_PP_LAYER_PARTITION")
    if found != _PARTITION:
        raise RuntimeError(
            f"{NAME} requires VLLM_PP_LAYER_PARTITION={_PARTITION}; found {found!r}"
        )


# audit: purpose=config.validate; effects=pure; role=internal
def _validate_spec(spec) -> None:
    parallel = spec.target_parallel_config
    if parallel.pipeline_parallel_size != 2 or parallel.tensor_parallel_size != 1:
        raise RuntimeError(f"{NAME} supports only target PP2/TP1")
    if spec.method != "mtp" or spec.num_speculative_tokens != 2:
        raise RuntimeError(f"{NAME} supports only MTP2")
    if spec.draft_parallel_config.tensor_parallel_size != 1:
        raise RuntimeError(f"{NAME} supports only draft TP1")


# audit: purpose=config.validate; effects=pure; role=internal
def _validate_runtime_config(vllm_config) -> None:
    spec = vllm_config.speculative_config
    if spec is None:
        raise RuntimeError(f"{NAME} requires speculative decoding")
    _validate_spec(spec)
    if vllm_config.scheduler_config.async_scheduling is not False:
        raise RuntimeError(f"{NAME} requires --no-async-scheduling")


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=callback
def apply() -> None:
    _require_partition()

    from vllm.config import replace
    from vllm.config.speculative import SpeculativeConfig
    import vllm.model_executor.models.qwen3_5_mtp as module

    if getattr(SpeculativeConfig, _MARKER, False):
        return

    cls = module.Qwen3_5MTP
    predictor = module.Qwen3_5MultiTokenPredictor

    # Build every source-sensitive replacement before mutating imported vLLM.
    predictor_forward = _rewrite(
        predictor.forward,
        [
            (
                "if get_pp_group().is_first_rank:",
                "if self._inference_manager_standalone_draft or "
                "get_pp_group().is_first_rank:",
            ),
            (
                "if not get_pp_group().is_last_rank:",
                "if not (self._inference_manager_standalone_draft or "
                "get_pp_group().is_last_rank):",
            ),
        ],
    )

    original_post_init = SpeculativeConfig.__post_init__
    original_predictor_init = predictor.__init__
    original_model_init = cls.__init__

    # audit: purpose=config.resolve; effects=state,unknown; role=callback
    @wraps(original_post_init)
    def post_init(self):
        original_post_init(self)
        _validate_spec(self)
        # The target remains PP2.  The small draft lives only on the target's
        # last rank, so validation and allocation see a standalone PP1 draft.
        self.draft_parallel_config = replace(
            self.draft_parallel_config, pipeline_parallel_size=1
        )

    # audit: purpose=patch.transform; effects=state,gpu,unknown; role=callback
    @wraps(original_predictor_init)
    def predictor_init(self, *args, **kwargs):
        original_predictor_init(self, *args, **kwargs)
        self._inference_manager_standalone_draft = True

    # audit: purpose=patch.transform; effects=state,gpu,unknown; role=callback
    @wraps(original_model_init)
    def model_init(self, *args, **kwargs):
        vllm_config = kwargs.get("vllm_config")
        if vllm_config is None and args:
            vllm_config = args[0]
        _validate_runtime_config(vllm_config)
        original_model_init(self, *args, **kwargs)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    # audit: purpose=patch.transform; effects=gpu,unknown; role=callback
    def make_empty_intermediate_tensors(self, *args, **kwargs):
        return self.model.make_empty_intermediate_tensors(*args, **kwargs)

    SpeculativeConfig.__post_init__ = post_init
    predictor.__init__ = predictor_init
    predictor.forward = predictor_forward
    cls.__init__ = model_init
    cls.supports_pp = True
    cls.make_empty_intermediate_tensors = make_empty_intermediate_tensors
    setattr(SpeculativeConfig, _MARKER, True)


if __name__ == "__main__":
    from types import SimpleNamespace

    spec = SimpleNamespace(
        method="mtp",
        num_speculative_tokens=2,
        target_parallel_config=SimpleNamespace(
            pipeline_parallel_size=2, tensor_parallel_size=1
        ),
        draft_parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    _validate_spec(spec)
    _require_partition({"VLLM_PP_LAYER_PARTITION": "38,26"})
