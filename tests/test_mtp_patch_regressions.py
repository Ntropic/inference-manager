from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from inference_manager.backends.vllm import patches
from inference_manager.monkey_patches import load_module


ROOT = Path(__file__).resolve().parent.parent
PATCH_ROOT = patches.PATCH_ROOT
VLLM = ROOT / ".venv/lib/python3.12/site-packages/vllm"


def _installed_function(path, name, class_name=None):
    path = VLLM / path
    if not path.is_file():
        pytest.skip("pinned vLLM source is unavailable")
    source = path.read_text()
    owner = ast.parse(source)
    if class_name:
        owner = next(
            node
            for node in owner.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
    function = next(
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    return ast.get_source_segment(source, function)


def test_conv_bounds_use_history_capacity_and_preserve_invalid_handling():
    patch = load_module(PATCH_ROOT / "qwen/qwen_gdn_mtp_bounds/patch_qwen_gdn_mtp_bounds.py", PATCH_ROOT)
    source = _installed_function(
        "model_executor/layers/mamba/ops/causal_conv1d.py",
        "_causal_conv1d_update_kernel",
    )
    function = ast.parse(patch._patch_conv_source(source)).body[0]
    # Execute the actual kernel prefix through its state-offset decision on CPU.
    # Stop before convolution math; GPU arithmetic is outside this CPU regression.
    stop = next(
        index
        for index, node in enumerate(function.body)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "conv_states_base"
    )
    function.body = function.body[:stop] + [
        ast.Return(value=ast.Name(id="conv_state_token_offset", ctx=ast.Load()))
    ]
    function.args = ast.arguments(
        posonlyargs=[],
        args=[ast.arg(arg="seqlen"), ast.arg(arg="state_len")],
        kwonlyargs=[],
        kw_defaults=[],
        defaults=[],
    )
    function.decorator_list = []
    code = compile(
        ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
        "<conv-bounds-cpu-check>",
        "exec",
    )

    class Scalar(int):
        def to(self, _dtype):
            return self

    for accepted, query_len, state_id in (
        (5, 2, 1),
        (1, 2, 1),
        (5, 5, 1),
        (0, 2, 1),
        (-1, 2, 1),
        (6, 2, 1),
        (5, 2, 0),
    ):
        stores, events = [], []
        memory = {100: accepted, 200: state_id, 300: 0, 301: query_len}
        namespace = dict(
            tl=SimpleNamespace(
                constexpr=int,
                int64=int,
                float32=float,
                program_id=lambda _axis: 0,
                arange=lambda *_: 0,
                load=lambda address: Scalar(memory[address]),
                zeros=lambda *_args, **_kwargs: 0,
                store=lambda address, value, **_kwargs: stores.append((address, value)),
                range=range,
                extra=SimpleNamespace(
                    cuda=SimpleNamespace(
                        gdc_wait=lambda: events.append("wait"),
                        gdc_launch_dependents=lambda: events.append("launch"),
                    )
                ),
            ),
            batch=1,
            dim=1,
            BLOCK_N=1,
            IS_APC_ENABLED=False,
            IS_VARLEN=True,
            IS_SPEC_DECODING=True,
            HAS_NULL_BLOCK=True,
            null_block_id=0,
            launch_pdl=True,
            conv_state_indices_ptr=200,
            stride_state_indices=1,
            query_start_loc_ptr=300,
            num_accepted_tokens_ptr=100,
            stride_x_token=1,
            stride_o_token=1,
            stride_o_dim=1,
            o_ptr=400,
        )
        exec(code, namespace)
        offset = namespace[function.name](5, 7)
        valid = state_id != 0 and 1 <= accepted <= 5
        assert offset == (accepted - 1 if valid else None)
        assert stores == (
            [(400 + index, 0) for index in range(query_len)]
            if state_id and not valid
            else []
        )
        assert events == (["wait"] if valid else ["wait", "launch"])


def test_shared_mtp_constructor_handles_tied_and_dedicated_weights(monkeypatch):
    for name in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.models",
        "vllm.model_executor.models.qwen3_5_mtp",
    ):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, attribute = name.rsplit(".", 1)
            setattr(sys.modules[parent], attribute, module)

    allocations = []

    class MissingLayer:
        def __init__(self, *_args, **_kwargs):
            pass

    class Embedding:
        def __init__(self, *_args, **_kwargs):
            allocations.append(type(self).__name__)
            self.weight = object()

    class Head(Embedding):
        def tie_weights(self, embedding):
            self.weight = embedding.weight
            return self

    class Predictor:
        def __init__(self, *_args, **_kwargs):
            self.embed_tokens = module.VocabParallelEmbedding()

    module.__dict__.update(
        VocabParallelEmbedding=Embedding,
        ParallelLMHead=Head,
        PPMissingLayer=MissingLayer,
        Qwen3_5MultiTokenPredictor=Predictor,
        get_pp_group=lambda: SimpleNamespace(world_size=1, is_last_rank=True),
        LogitsProcessor=lambda *_: None,
        maybe_prefix=lambda _prefix, suffix: suffix,
        VllmConfig=object,
        super=lambda: SimpleNamespace(__init__=lambda: None),
    )
    # Run the installed constructor; stub only the model's allocations/imports.
    source = _installed_function(
        "model_executor/models/qwen3_5_mtp.py", "__init__", "Qwen3_5MTP"
    )
    exec(compile(source, "<mtp-init-cpu-check>", "exec"), module.__dict__)
    module.Qwen3_5MTP = type(
        "Qwen3_5MTP",
        (),
        {
            "__init__": module.__init__,
            "load_weights": lambda _self, weights: list(weights),
        },
    )
    patch = load_module(PATCH_ROOT / "qwen/qwen_mtp_shared_weights/patch_qwen_mtp_shared_weights.py", PATCH_ROOT)
    patch.apply()
    weights = [
        (name, object())
        for name in ("model.embed_tokens.weight", "lm_head.weight", "mtp.fc.weight")
    ]

    for dedicated in (False, True):
        for tied in (False, True):
            allocations.clear()
            config = SimpleNamespace(
                mtp_use_dedicated_embeddings=dedicated,
                tie_word_embeddings=tied,
                vocab_size=10,
                hidden_size=2,
            )
            before = vars(config).copy()
            vllm_config = SimpleNamespace(
                model_config=SimpleNamespace(hf_text_config=config),
                cache_config=SimpleNamespace(mamba_cache_mode="align"),
                quant_config=None,
            )
            model = module.Qwen3_5MTP(vllm_config=vllm_config)
            assert allocations == (["Embedding", "Head"] if dedicated else [])
            assert model.load_weights(iter(weights)) == (
                weights if dedicated else weights[2:]
            )
            assert model.model._inference_manager_shared_weights is (not dedicated)
            if tied:
                if dedicated:
                    assert model.lm_head.weight is model.model.embed_tokens.weight
                else:
                    assert model.lm_head is model.model.embed_tokens
            assert vars(config) == before
            assert module.VocabParallelEmbedding is Embedding
            assert module.ParallelLMHead is Head
