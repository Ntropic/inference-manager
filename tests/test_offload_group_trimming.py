from __future__ import annotations

import ast
import itertools
import sys
from enum import Enum, auto
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from inference_manager.backends.vllm import patches
from inference_manager.monkey_patches import load_module


ROOT = Path(__file__).resolve().parent.parent
PATCH_ROOT = patches.PATCH_ROOT
SCHEDULER = ROOT / (
    ".venv/lib/python3.12/site-packages/vllm/distributed/kv_transfer/"
    "kv_connector/v1/offloading/scheduler.py"
)


class LookupResult(Enum):
    HIT = auto()
    HIT_PENDING = auto()
    RETRY = auto()
    MISS = auto()


H, P, R, M = LookupResult


@pytest.fixture
def schedulers(monkeypatch):
    if not SCHEDULER.is_file():
        pytest.skip("pinned vLLM source is unavailable")
    owner = next(
        node
        for node in ast.parse(SCHEDULER.read_text()).body
        if isinstance(node, ast.ClassDef)
        and node.name == "OffloadingConnectorScheduler"
    )
    names = (
        "_lookup_complete_chunks",
        "_maximal_prefix_lookup",
        "_sliding_window_lookup",
    )
    functions = [node for node in owner.body if getattr(node, "name", None) in names]
    module = ModuleType("offload_scheduler_review")
    module.__dict__.update(
        LookupResult=LookupResult,
        cdiv=lambda a, b: (a + b - 1) // b,
        round_down=lambda a, b: a // b * b,
        logger=SimpleNamespace(debug=lambda *_: None),
    )
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(SCHEDULER), "exec"),
        module.__dict__,
    )
    methods = {name: getattr(module, name) for name in names}
    original = type("OriginalScheduler", (), methods)
    module.OffloadingConnectorScheduler = type("PatchedScheduler", (), methods)
    package = ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.offloading")
    package.scheduler = module
    monkeypatch.setitem(sys.modules, package.__name__, package)
    patch = load_module(PATCH_ROOT / "qwen/kv_offload_group_trimming/patch_kv_offload_group_trimming.py", PATCH_ROOT)
    patch.apply()
    patched = module.OffloadingConnectorScheduler._lookup_complete_chunks
    patch.apply()
    assert module.OffloadingConnectorScheduler._lookup_complete_chunks is patched
    assert original._lookup_complete_chunks is not patched
    return original, module.OffloadingConnectorScheduler


def _lookup(cls, groups, states, *, local=0, block=16, length=None, loading=()):
    """Execute installed lookup logic with only the cache backend stubbed."""
    blocks = (block,) * len(groups) if isinstance(block, int) else block
    if length is None:
        length = min(len(state) * size for state, size in zip(states, blocks)) + 7
    scheduler = cls()
    scheduler.manager = SimpleNamespace(lookup=lambda key, _: states[key[0]][key[1]])
    scheduler._events_tracker = SimpleNamespace(record_lookup=lambda *_: None)
    scheduler._chunks_being_loaded = set(loading)
    scheduler._sliding_window_groups = tuple(
        i for i, (_, window) in enumerate(groups) if window is not None
    )
    scheduler._lookup_groups = (
        tuple(i for i, (_, window) in enumerate(groups) if window is None)
        + scheduler._sliding_window_groups
    )
    scheduler._mamba_align_size = (
        blocks[scheduler._sliding_window_groups[0]]
        if scheduler._sliding_window_groups
        else None
    )
    scheduler.config = SimpleNamespace(
        kv_group_configs=[
            SimpleNamespace(
                tokens_per_chunk=size,
                is_eagle_group=eagle,
                sliding_window_size_in_chunks=window,
            )
            for (eagle, window), size in zip(groups, blocks)
        ]
    )
    request = SimpleNamespace(
        num_locally_computed_tokens=local,
        req=SimpleNamespace(num_tokens=length, request_id="cpu-regression"),
        req_context=None,
        group_states=[
            SimpleNamespace(offload_keys=[(i, k) for k in range(len(state))])
            for i, state in enumerate(states)
        ],
    )
    return scheduler._lookup_complete_chunks(request)


@pytest.mark.parametrize("full_groups", [1, 4, 8])
def test_split_full_groups_preserve_the_same_safe_boundary(schedulers, full_groups):
    original, patched = schedulers
    groups = ((True, None),) * full_groups + ((True, 1),) * 3
    states = ((H,) * 5,) * len(groups)
    assert _lookup(patched, groups, states) == 64
    assert _lookup(original, groups, states) == max(0, 5 - full_groups) * 16


@pytest.mark.parametrize(
    "block,full,sliding,eagle,before,after",
    [
        (2784, 1, 3, False, [13920, 0, 2784, 13920, 0], [13920, 0, 2784, 13920, 0]),
        (2864, 1, 3, True, [11456, 0, 0, 11456, 0], [11456, 0, 0, 11456, 0]),
        (2880, 4, 11, True, [2880, 0, 0, 2880, 0], [11520, 0, 0, 11520, 0]),
    ],
    ids=["plain", "mtp4", "dflash5"],
)
def test_profile_corpus_prefix_hits(
    schedulers, block, full, sliding, eagle, before, after
):
    groups = ((eagle, None),) * full + ((eagle, 1),) * sliding
    for cls, expected in zip(schedulers, (before, after)):
        actual = []
        for length in (16333, 461, 4045, 16333, 461):
            states = ((H,) * (length // block),) * len(groups)
            actual.append(_lookup(cls, groups, states, block=block, length=length))
        assert actual == expected


@pytest.mark.parametrize(
    "state,expected",
    [
        ((H, H, H), 32),
        ((H, H, M), 16),
        ((H, M, M), 0),
        ((M, H, H), 0),
        ((H, P, H), None),
        ((H, H, P), None),
        ((H, H, R), None),
    ],
)
def test_full_group_requires_a_ready_safety_chunk(schedulers, state, expected):
    assert _lookup(schedulers[1], ((True, None),), (state,)) == expected


@pytest.mark.parametrize("pending", [P, R])
def test_extra_full_group_guard_query_preserves_deferral(schedulers, pending):
    states = ((H, H, H, M, M), (H, H, pending, H, H))
    assert _lookup(schedulers[1], ((True, None),) * 2, states) is None


@pytest.mark.parametrize("local,expected", [(16, 32), (17, 31), (32, 16)])
def test_locally_computed_prefix_does_not_require_cpu_chunks(
    schedulers, local, expected
):
    assert (
        _lookup(schedulers[1], ((True, None),), ((M, H, H, H),), local=local)
        == expected
    )


def test_only_loaded_chunks_wait_for_existing_transfers(schedulers):
    groups, states = ((True, None),), ((H, H, H),)
    assert _lookup(schedulers[1], groups, states, loading=((0, 0),)) is None
    assert _lookup(schedulers[1], groups, states, loading=((0, 2),)) == 32


def _safe_boundary(groups, states, local):
    # Independent oracle: enumerate boundaries, requiring the loaded prefix/window
    # and one following ready chunk for each speculative group.
    best = 0
    for end in range(len(states[0]) + 1):
        if end * 16 - local < 16:
            continue
        for (eagle, window), state in zip(groups, states):
            start = local // 16 if window is None else max(local // 16, end - window)
            stop = end + int(eagle)
            if stop > len(state) or any(state[k] is not H for k in range(start, stop)):
                break
        else:
            best = end * 16 - local
    return best


def test_bounded_reference_for_missing_pending_and_mixed_group_types(schedulers):
    patterns = (
        (H, H, H),
        (H, H, M),
        (H, M, M),
        (M, M, M),
        (H, M, H),
        (M, P, H),
        (H, H, P),
        (H, H, R),
        (P, H, H),
    )
    layouts = (
        ((True, None), (True, None)),
        ((True, None), (True, 1)),
        ((False, None), (True, 1)),
        ((True, None), (False, 1)),
        ((False, None), (False, 2)),
    )
    for groups, states, local in itertools.product(
        layouts, itertools.product(patterns, repeat=2), (0, 1, 16)
    ):
        actual = _lookup(schedulers[1], groups, states, local=local)
        expected = _safe_boundary(groups, states, local)
        assert actual is None or 0 <= actual <= expected, (groups, states, local)
        if all(value in (H, M) for state in states for value in state):
            assert actual == expected, (groups, states, local)


@pytest.mark.parametrize(
    "earlier,expected", [((M, M, H, H, H), 0), ((M, H, H, H, H), 32)]
)
def test_sliding_groups_reconfirm_a_tightened_boundary(schedulers, earlier, expected):
    full = [((True, None), (H,) * 5)] * 2
    sliding = [((True, 1), earlier), ((True, 1), (H, H, H, M, M))]
    for order in itertools.permutations(full + sliding):
        groups, states = zip(*order)
        assert _lookup(schedulers[1], groups, states) == expected


@pytest.mark.parametrize("local", [0, 1, 32])
def test_mixed_chunk_sizes_keep_a_safe_common_boundary(schedulers, local):
    for blocks in set(itertools.permutations((16, 16, 32, 32))):
        groups = ((True, None),) * 4 + ((True, 1),)
        blocks = blocks + (32,)
        states = tuple((H,) * (103 // size) for size in blocks)
        assert (
            _lookup(
                schedulers[1], groups, states, block=blocks, length=103, local=local
            )
            == 64 - local
        )


@pytest.mark.parametrize("change", ["condition", "comment", "duplicate"])
def test_unrecognized_source_is_rejected(change):
    patch = load_module(PATCH_ROOT / "qwen/kv_offload_group_trimming/patch_kv_offload_group_trimming.py", PATCH_ROOT)
    source = f"{patch._OLD}\n{patch._COMMENT}"
    if change == "duplicate":
        source += f"\n{patch._OLD}"
    else:
        source = source.replace(
            patch._OLD if change == "condition" else patch._COMMENT, ""
        )
    with pytest.raises(RuntimeError, match="unsupported vLLM offload lookup source"):
        patch._patch_source(source)
