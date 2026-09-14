"""Resource policy scenarios without processes, HTTP, or GPUs."""

from dataclasses import replace

import pytest

from inference_manager.contracts import (
    ConfigurationIdentity,
    GPUState,
    OffloadMode,
    RequestBinding,
    ResidentSnapshot,
    Resources,
    ResourceSnapshot,
)
from inference_manager.scheduler import schedule


def config(
    name, *, gpus=("A",), startup=6.0, idle=4.0, active=10.0, margin=2.0, **memory
):
    return {
        "name": name,
        "backend": "fake",
        "gpu_ids": gpus,
        "offload_modes": ("host", "discard"),
        "memory": {
            "estimates": {
                state: {gpu: value for gpu in gpus}
                for state, value in (
                    ("startup", startup),
                    ("idle", idle),
                    ("active", active),
                    ("offloaded:host", 1.0),
                    ("resume:host", 10.0),
                )
            },
            "sharing_margin_gib": margin,
            "concurrency": None,
            "exclusivity": "none",
            **memory,
        },
    }


def identity(configuration):
    return ConfigurationIdentity(configuration["name"], (), "runtime", (), "")


def resources(value, gpus=("A",), host=None):
    return Resources(tuple((gpu, value) for gpu in gpus), host)


def resident(
    configuration, *, state="idle", current=4.0, active=0, modes=(), mode=None
):
    return ResidentSnapshot(
        configuration["name"],
        configuration,
        identity(configuration),
        state,
        resources(current, configuration["gpu_ids"]),
        modes,
        active,
        mode,
    )


def request(configuration, *, instance="", kind="inference", name=None):
    return RequestBinding(
        name or configuration["name"] + "-request",
        instance,
        configuration,
        identity(configuration),
        kind,
    )


def snapshot(
    waiting,
    residents=(),
    *,
    total=24.0,
    external=0.0,
    host=64.0,
    reservations=(),
    policy="fair",
    gpus=("A",),
):
    return ResourceSnapshot(
        tuple(GPUState(gpu, total, external) for gpu in gpus),
        host,
        tuple(residents),
        tuple(waiting),
        tuple(reservations),
        policy,
    )


def test_retains_idle_residents_and_reserves_active_increment_once():
    first, second = config("first"), config("second", active=8.0)
    ready = resident(first)
    (decision,) = schedule(
        snapshot([request(first, instance="first")], [ready, resident(second)])
    )
    assert decision.action == "infer"
    assert decision.reservation == resources(8.0)  # 10 active +2 margin -4 observed.
    busy = replace(ready, state="executing", active_requests=7)
    (decision,) = schedule(
        snapshot([request(first, instance="first")], [busy, resident(second)])
    )
    assert decision.action == "infer"
    assert decision.reservation == resources(8.0)


def test_shared_margins_apply_once_and_solo_has_no_sharing_margin():
    first, second = config("first", active=10), config("second", idle=2)
    pending = request(first)
    (decision,) = schedule(snapshot([pending], total=10))
    assert decision.action == "load"
    assert decision.reservation == resources(10)
    (decision,) = schedule(snapshot([pending], [resident(second, current=2)], total=16))
    assert decision.action == "load"  # (10+2) + (2+2) ==16, not 18 or 20.
    assert decision.reservation == resources(12)


def test_idle_residency_with_serialized_inference():
    first, second = config("first", active=14), config("second", active=14)
    a, b = resident(first), resident(second, state="executing", active=1, current=14)
    (decision,) = schedule(
        snapshot([request(first, instance="first")], [a, b], total=24)
    )
    assert decision.action == "wait"
    (decision,) = schedule(
        snapshot(
            [request(first, instance="first")],
            [a, replace(b, state="idle", active_requests=0, current=resources(4))],
            total=24,
        )
    )
    assert decision.action == "infer"


def test_busy_budget_shortfall_does_not_pointlessly_evict_idle_neighbors():
    first, second, idle = (
        config("first", active=14),
        config("second", active=14),
        config("idle", idle=2),
    )
    running = resident(first, state="executing", active=1, current=14)
    (decision,) = schedule(
        snapshot([request(second)], [running, resident(idle, current=2)], total=24)
    )
    assert decision.action == "wait"


@pytest.mark.parametrize("gpus", [("GPU-A", "GPU-B"), ("AMD-0000000000000001", "AMD-0000000000000002")])
def test_multi_gpu_shortfall_cannot_be_hidden_by_aggregate_free_memory(gpus):
    configuration = config("parallel", gpus=gpus, active=10)
    state = snapshot([request(configuration)], total=30, gpus=gpus)
    state = replace(state, gpus=(GPUState(gpus[0], 30, 0), GPUState(gpus[1], 8, 0)))
    (decision,) = schedule(state)
    assert decision.action == "reject"
    assert gpus[1] in decision.reason


def test_external_allocations_queue_a_request_that_fits_the_physical_gpu():
    (decision,) = schedule(
        snapshot([request(config("model", active=10))], total=16, external=7)
    )
    assert decision.action == "wait"


def test_unknown_startup_does_not_hide_a_known_impossible_active_lower_bound():
    (decision,) = schedule(
        snapshot([request(config("large", startup=None, active=100))], total=16)
    )
    assert decision.action == "reject"


@pytest.mark.parametrize("state", ["starting", "offloading", "resuming", "stopping"])
def test_transitions_never_credit_a_future_release(state):
    first, second = config("first"), config("second", active=8)
    changing = resident(first, state=state, current=12)
    (decision,) = schedule(
        snapshot(
            [request(second)],
            [changing],
            total=16,
            reservations=(("first", resources(2)),),
        )
    )
    assert decision.action == "wait"


@pytest.mark.parametrize("state", ["idle", "executing"])
def test_owned_reservations_do_not_double_count_current_or_projected_budget(state):
    first, second = config("first", active=8, idle=8), config("second", active=6)
    changing = resident(first, state=state, current=4, active=int(state == "executing"))
    (decision,) = schedule(
        snapshot(
            [request(second)],
            [changing],
            total=20,
            reservations=(("first", resources(6)),),
        )
    )
    assert decision.action == "load"  # first max(4+6,8+2)=10; second6+2=8.


@pytest.mark.parametrize("gpus", [("GPU-A", "GPU-B"), ("GPU-A", "AMD-0000000000000001")])
def test_pending_load_reservation_blocks_overlap_but_not_independent_gpu(gpus):
    first, second = config("first", gpus=(gpus[0],), active=10), config("second", gpus=(gpus[1],))
    state = snapshot(
        [request(first), request(second)],
        total=16,
        gpus=gpus,
        reservations=(("pending", resources(12, gpus=(gpus[0],))),),
    )
    assert [decision.action for decision in schedule(state)] == ["wait", "load"]


def test_pending_unknown_cpu_load_is_exclusive_until_its_instance_exists():
    state = snapshot(
        [request(config("model"))], reservations=(("cpu-start", Resources()),)
    )
    assert schedule(state)[0].action == "wait"


def test_same_gpu_transition_waits_even_when_its_old_reservation_would_fit():
    first, second = config("first"), config("second")
    starting = resident(first, state="starting", current=1)
    (decision,) = schedule(
        snapshot(
            [request(second)],
            [starting],
            total=64,
            reservations=(("first", resources(5)),),
        )
    )
    assert decision.action == "wait"


def test_offload_is_confirmed_before_work_is_admitted_and_resumes_same_resident():
    llm, image = config("llm", active=16), config("image", active=12, idle=2)
    mode = OffloadMode("host", resources(1, host=8), resources(16))
    awake = resident(llm, current=16, modes=(mode,))
    (first,) = schedule(snapshot([request(image)], [awake], total=24))
    assert (first.action, first.instance_id, first.offload_mode) == (
        "offload",
        "llm",
        "host",
    )
    assert first.reservation == Resources(host_gib=8)
    sleeping = replace(
        awake, state="offloaded", current=resources(1), offload_mode="host"
    )
    (second,) = schedule(snapshot([request(image)], [sleeping], total=24))
    assert second.action == "load"
    (third,) = schedule(
        snapshot(
            [request(llm, instance="llm")],
            [sleeping, resident(image, current=2)],
            total=24,
        )
    )
    assert (third.action, third.instance_id) == ("resume", "llm")
    assert third.reservation == resources(
        17
    )  # max(resume10,active16)+margin2 -actual1.


@pytest.mark.parametrize(
    "require_budget,budget,native,expected",
    [
        (False, {}, 16, "resume"),
        (True, {}, 16, "stop"),
        (True, {"A": 16}, 16, "resume"),
        (False, {}, None, "stop"),
    ],
)
def test_first_resume_uses_final_native_bound_without_bypassing_budget_authorization(
    require_budget, budget, native, expected
):
    configuration = config(
        "model",
        active=16,
        require_explicit_budget=require_budget,
        service_budget_gib=budget,
    )
    configuration["memory"]["estimates"]["resume:host"] = {"A": None}
    mode = OffloadMode("host", resources(1, host=8), resources(native))
    sleeping = resident(
        configuration, state="offloaded", current=1, modes=(mode,), mode="host"
    )
    neighbor = resident(config("neighbor", idle=2), current=2)
    (decision,) = schedule(
        snapshot(
            [request(configuration, instance="model", kind="control")],
            [sleeping, neighbor],
            total=24,
        )
    )
    assert decision.action == expected


def test_resume_reserves_a_known_additional_host_requirement():
    configuration = config("model")
    mode = OffloadMode("host", resources(1, host=8), resources(10, host=4))
    sleeping = resident(
        configuration, state="offloaded", current=1, modes=(mode,), mode="host"
    )
    state = snapshot([request(configuration, instance="model")], [sleeping], host=3)
    assert schedule(state)[0].action == "wait"
    (decision,) = schedule(replace(state, host_available_gib=8))
    assert decision.action == "resume"
    assert decision.reservation.host_gib == 4


def test_offloaded_residual_that_is_still_too_large_causes_stop():
    first, second = config("first", idle=12), config("second", active=12)
    sleeping = resident(first, state="offloaded", current=10, mode="host")
    (decision,) = schedule(snapshot([request(second)], [sleeping], total=24))
    assert (decision.action, decision.instance_id) == ("stop", "first")


@pytest.mark.parametrize("host", [None, 7])
def test_insufficient_or_unknown_host_ram_skips_offload(host):
    first, second = config("first"), config("second", active=12)
    mode = OffloadMode("host", resources(1, host=8), resources(10))
    (decision,) = schedule(
        snapshot(
            [request(second)],
            [resident(first, current=16, modes=(mode,))],
            total=24,
            host=host,
        )
    )
    assert decision.action == "stop"


def test_host_reservations_and_ineligible_modes_are_respected():
    first, second = config("first"), config("second", active=12)
    mode = OffloadMode("host", resources(1, host=8), resources(10))
    state = snapshot(
        [request(second)],
        [resident(first, current=16, modes=(mode,))],
        total=24,
        host=10,
        reservations=(("other", Resources(host_gib=3)),),
    )
    assert schedule(state)[0].action == "stop"
    bad = replace(mode, ineligible_reason="native state cannot be saved")
    state = replace(
        state, reservations=(), residents=(resident(first, current=16, modes=(bad,)),)
    )
    assert schedule(state)[0].action == "stop"


def test_unknown_offload_residual_can_be_measured_naturally_once():
    first, second = config("first"), config("second", active=12)
    mode = OffloadMode("host", resources(None, host=8), resources(10))
    awake = resident(first, current=16, modes=(mode,))
    (decision,) = schedule(snapshot([request(second)], [awake], total=24))
    assert decision.action == "offload"
    asleep = replace(
        awake, state="offloaded", offload_mode="host", current=resources(14)
    )
    assert schedule(snapshot([request(second)], [asleep], total=24))[0].action == "stop"


def test_selects_a_configured_mode_that_releases_enough_memory():
    first, second = config("first"), config("second", active=12)
    modes = (
        OffloadMode("host", resources(10, host=8), resources(10)),
        OffloadMode("discard", resources(1, host=4), resources(10)),
    )
    (decision,) = schedule(
        snapshot(
            [request(second)], [resident(first, current=16, modes=modes)], total=24
        )
    )
    assert (decision.action, decision.offload_mode) == ("offload", "discard")


def test_unknown_requested_configuration_calibrates_alone_even_with_offloaded_resident():
    unknown, first = config("unknown", active=None), config("first")
    sleeping = resident(first, state="offloaded", current=0, mode="host")
    assert schedule(snapshot([request(unknown)], [sleeping]))[0].action == "stop"
    (decision,) = schedule(snapshot([request(unknown)]))
    assert decision.action == "load"
    assert decision.reservation == resources(None)


@pytest.mark.parametrize(
    "gpus,inventory,external", [((), (), 0), (("A",), (), 0), (("A",), ("A",), None)]
)
def test_portable_hosts_and_unavailable_telemetry_allow_a_sole_attempt(
    gpus, inventory, external
):
    configuration = config("portable", gpus=gpus)
    assert (
        schedule(snapshot([request(configuration)], gpus=inventory, external=external))[
            0
        ].action
        == "load"
    )


@pytest.mark.parametrize(
    "exclusivity,gpus,expected",
    [("gpu", ("A",), "wait"), ("gpu", ("B",), "load"), ("manager", ("B",), "wait")],
)
def test_exclusive_scopes_never_interrupt_active_work(exclusivity, gpus, expected):
    first, second = (
        config("first", exclusivity=exclusivity),
        config("second", gpus=gpus),
    )
    running = resident(first, state="executing", current=10, active=1)
    assert (
        schedule(snapshot([request(second)], [running], gpus=("A", "B")))[0].action
        == expected
    )


def test_fairness_blocks_new_batching_ahead_of_old_conflict_but_not_independent_gpu():
    current, old, independent = (
        config("current", active=16),
        config("old", active=16),
        config("independent", gpus=("B",)),
    )
    running = resident(current, state="executing", current=16, active=2)
    state = snapshot(
        [request(old), request(current, instance="current"), request(independent)],
        [running],
        total=24,
        gpus=("A", "B"),
    )
    decisions = schedule(state)
    assert [item.action for item in decisions] == ["wait", "wait", "load"]
    assert "older" in decisions[1].reason
    preferred = schedule(replace(state, policy="resident-first"))
    assert (preferred[0].action, preferred[0].instance_id) == ("infer", "current")


def test_blocked_oldest_waiter_keeps_priority_while_an_independent_gpu_progresses():
    oldest, younger, independent = (
        config("oldest"),
        config("younger"),
        config("independent", gpus=("B",)),
    )
    pending = request(oldest)
    state = replace(
        snapshot([pending, request(younger), request(independent)], gpus=("A", "B")),
        blocked=((pending.request_id, "waiting to retry a refused stop"),),
    )
    decisions = schedule(state)
    assert [item.action for item in decisions] == ["wait", "wait", "load"]
    assert decisions[0].reason == "waiting to retry a refused stop"
    assert "older" in decisions[1].reason


def test_concurrency_limit_queues_jobs_without_blocking_an_independent_gpu():
    first, second = config("first", concurrency=1), config("second", gpus=("B",))
    state = snapshot(
        [request(first, instance="first", kind="job"), request(second)],
        [resident(first, state="executing", active=1)],
        gpus=("A", "B"),
    )
    assert [item.action for item in schedule(state)] == ["wait", "load"]


def test_cancelled_waiter_disappears_from_snapshot_and_no_longer_blocks_queue():
    current, oldest = config("current", active=16), config("oldest", active=16)
    running = resident(current, state="executing", current=16, active=1)
    younger = request(current, instance="current")
    state = snapshot([request(oldest), younger], [running])
    assert [item.action for item in schedule(state)] == ["wait", "wait"]
    assert schedule(replace(state, waiting=(younger,)))[0].action == "infer"


def test_failed_idle_transition_requires_stop_and_failed_active_work_waits():
    configuration = config("broken")
    failed = resident(configuration, state="failed", current=12)
    state = snapshot([request(configuration, instance="broken")], [failed])
    assert schedule(state)[0].action == "stop"
    assert (
        schedule(replace(state, residents=(replace(failed, active_requests=1),)))[
            0
        ].action
        == "wait"
    )


def test_observations_admit_without_an_active_budget_or_concurrency_slot():
    configuration = config("ready", active=None, concurrency=1)
    running = resident(configuration, state="executing", active=1)
    (decision,) = schedule(
        snapshot(
            [request(configuration, instance="ready", kind="observation")], [running]
        )
    )
    assert decision.action == "infer"
    assert decision.reservation == Resources()


def test_rejected_old_request_does_not_hold_new_work_and_only_one_action_is_returned():
    bad, first, second = (
        config("bad", active=100),
        config("first"),
        config("second", gpus=("B",)),
    )
    state = snapshot([request(bad), request(first), request(second)], gpus=("A", "B"))
    assert [item.action for item in schedule(state)] == ["reject", "load", "wait"]
    assert schedule(state) == schedule(state)  # Snapshot and policy are immutable/pure.
