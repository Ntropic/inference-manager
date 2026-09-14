"""Pure resource decisions; the admission service executes and confirms them."""

from __future__ import annotations

from dataclasses import replace

from .contracts import Decision, Resources, ResourceSnapshot

_TRANSITIONAL = {"starting", "offloading", "resuming", "stopping"}


# audit: purpose=memory.budget; effects=pure; role=internal
def _memory(configuration):
    return configuration.get("memory", {})


# audit: purpose=gpu.assign; effects=pure; role=internal
def _scope(configuration):
    return set(configuration.get("gpu_ids", ()))


# audit: purpose=gpu.assign; effects=pure; role=internal
def _overlap(first, second):
    a, b = _scope(first), _scope(second)
    return (
        not a
        or not b
        or _memory(first).get("exclusivity") == "manager"
        or _memory(second).get("exclusivity") == "manager"
        or bool(a & b)
    )


# audit: purpose=memory.budget; effects=pure; role=internal
def _maximum(*values):
    return max((value for value in values if value is not None), default=None)


# audit: purpose=state.observe; effects=pure; role=internal
def _state(resident):
    if resident.state == "offloaded":
        return f"offloaded:{resident.offload_mode}"
    return (
        "active"
        if resident.state == "executing" or resident.active_requests
        else "idle"
    )


# audit: purpose=memory.budget; effects=pure; role=internal
def _estimate(configuration, state, gpu):
    return _memory(configuration).get("estimates", {}).get(state, {}).get(gpu)


# audit: purpose=state.observe; effects=pure; role=internal
def _resident(snapshot, request):
    return next(
        (
            resident
            for resident in snapshot.residents
            if resident.identity == request.identity
            and (not request.instance_id or resident.instance_id == request.instance_id)
        ),
        None,
    )


# audit: purpose=memory.budget; effects=pure; role=internal
def _required_states(request, resident, action):
    states = []
    if action == "load":
        states.append("startup")
    elif action == "resume":
        states.append(f"resume:{resident.offload_mode}")
    if request.kind in {"inference", "job"}:
        states.append("active")
    return states


# audit: purpose=memory.budget; effects=pure; role=internal
def _required_estimate(request, resident, state, gpu):
    value = _estimate(request.configuration, state, gpu)
    memory = _memory(request.configuration)
    if (
        value is None
        and state.startswith("resume:")
        and resident is not None
        and (
            not memory.get("require_explicit_budget")
            or gpu in memory.get("service_budget_gib", {})
        )
    ):
        # Executor mode estimates already apply explicit overrides, including None.
        mode = next(
            (
                mode
                for mode in resident.offload_modes
                if mode.name == resident.offload_mode
            ),
            None,
        )
        if mode:
            value = dict(mode.resume.gpu_gib).get(gpu)
    return value


# audit: purpose=memory.budget; effects=pure; role=internal
def _peak(request, resident, action):
    states = _required_states(request, resident, action)
    return {
        gpu: None
        if any(value is None for value in values)
        else max(values, default=0.0)
        for gpu in _scope(request.configuration)
        for values in [
            [_required_estimate(request, resident, state, gpu) for state in states]
        ]
    }


# audit: purpose=scheduling.decide; effects=pure; role=internal
def _decision(action, request, reason, *, resident=None, reservation=None, mode=None):
    return Decision(
        action,
        reason,
        reservation or Resources(),
        request.request_id,
        resident.instance_id if resident else None,
        mode,
    )


# audit: purpose=memory.budget; effects=pure; role=internal
def _usage(snapshot, request, target, peak, *, replacement=None):
    """Combine owned reservations with projections, counting each resident once."""
    reservations = dict(snapshot.reservations)
    selected = _scope(request.configuration)
    sharing = {
        gpu: sum(gpu in _scope(item.configuration) for item in snapshot.residents)
        + (target is None and gpu in selected)
        > 1
        for gpu in {gpu.gpu_id for gpu in snapshot.gpus} | selected
    }
    totals = {gpu.gpu_id: gpu.external_gib for gpu in snapshot.gpus}

    # audit: purpose=memory.budget; effects=state; role=internal
    def add(gpu, value):
        previous = totals.get(gpu)
        totals[gpu] = (
            previous + value if previous is not None and value is not None else None
        )

    for resident in snapshot.residents:
        owned = dict(reservations.pop(resident.instance_id, Resources()).gpu_gib)
        current = dict(resident.current.gpu_gib)
        config = resident.configuration
        for gpu in _scope(config) | current.keys() | owned.keys():
            actual = current.get(gpu)
            reserved = owned.get(gpu, 0.0)
            allocated = (
                actual + reserved
                if actual is not None and reserved is not None
                else None
            )
            if replacement and replacement[0] == resident.instance_id:
                projected = dict(replacement[1].gpu_gib).get(gpu)
                allocated = projected
            elif resident is target:
                projected = peak.get(gpu)
            elif resident.state in _TRANSITIONAL:
                add(gpu, allocated)
                continue
            else:
                projected = _estimate(config, _state(resident), gpu)
                if resident.state == "failed" and not resident.active_requests:
                    projected = None
                if _state(resident) == "active" and projected is None:
                    add(gpu, None)
                    continue
            margin = (
                _memory(config).get("sharing_margin_gib", 2.0)
                if sharing.get(gpu)
                else 0.0
            )
            # Reservations already include their margin; the projection adds it once.
            projected = (
                _maximum(actual, projected)
                if replacement is None or replacement[0] != resident.instance_id
                else projected
            )
            contribution = _maximum(
                allocated, projected + margin if projected is not None else None
            )
            if gpu in owned and allocated is None:
                contribution = None
            add(gpu, contribution)
    if target is None:
        for gpu, projected in peak.items():
            margin = (
                _memory(request.configuration).get("sharing_margin_gib", 2.0)
                if sharing.get(gpu)
                else 0.0
            )
            add(gpu, projected + margin if projected is not None else None)
    for reservation in reservations.values():
        for gpu, value in reservation.gpu_gib:
            add(gpu, value)
    return totals, sharing


# audit: purpose=memory.budget; effects=pure; role=internal
def _blocked_gpus(snapshot, usage, selected):
    capacity = {gpu.gpu_id: gpu.total_gib for gpu in snapshot.gpus}
    return {
        gpu
        for gpu in selected
        if gpu not in capacity or usage.get(gpu) is None or usage[gpu] > capacity[gpu]
    }


# audit: purpose=scheduling.decide; effects=pure; role=internal
def _evaluate(snapshot, request):
    blocked_reason = dict(snapshot.blocked).get(request.request_id)
    if blocked_reason is not None:
        return _decision("wait", request, blocked_reason)
    target = _resident(snapshot, request)
    if request.instance_id and target is None:
        return _decision("reject", request, "the bound resident is no longer available")
    if target and target.state in _TRANSITIONAL:
        return _decision(
            "wait", request, f"resident is {target.state}", resident=target
        )
    if target and target.state == "failed":
        action = "wait" if target.active_requests else "stop"
        return _decision(
            action, request, "failed resident requires cleanup", resident=target
        )
    if request.request_id in dict(snapshot.reservations):
        return _decision("wait", request, "a resource transition is already reserved")
    work = request.kind in {"inference", "job"}
    if target and target.state in {"idle", "executing"} and not work:
        return _decision("infer", request, "resident is ready", resident=target)
    limit = _memory(request.configuration).get("concurrency")
    if target and work and limit is not None and target.active_requests >= limit:
        return _decision(
            "wait", request, "entry concurrency limit is occupied", resident=target
        )
    action = (
        "load"
        if target is None
        else "resume"
        if target.state == "offloaded"
        else "infer"
    )
    peak = _peak(request, target, action)
    selected = _scope(request.configuration)
    inventory = {gpu.gpu_id: gpu for gpu in snapshot.gpus}
    # An unknown phase must not hide a known impossible lower bound in another.
    for gpu in peak:
        value = _maximum(
            *(
                _required_estimate(request, target, state, gpu)
                for state in _required_states(request, target, action)
            )
        )
        device = inventory.get(gpu)
        if value is not None and device is not None and value > device.total_gib:
            return _decision(
                "reject",
                request,
                f"requested peak cannot fit on {gpu}",
                resident=target,
            )
        if (
            value is not None
            and device is not None
            and device.external_gib is not None
            and value > device.total_gib - device.external_gib
        ):
            return _decision(
                "wait", request, f"external allocations occupy {gpu}", resident=target
            )
    unknown = not selected or any(
        value is None or gpu not in inventory or inventory[gpu].external_gib is None
        for gpu, value in peak.items()
    )
    exclusive = (
        unknown or _memory(request.configuration).get("exclusivity", "none") != "none"
    )
    others = [
        item
        for item in snapshot.residents
        if item is not target and _overlap(request.configuration, item.configuration)
    ]
    if any(item.state in _TRANSITIONAL for item in others):
        return _decision(
            "wait",
            request,
            "a conflicting resource transition must finish",
            resident=target,
        )
    unbound = [
        value
        for owner, value in snapshot.reservations
        if owner not in {item.instance_id for item in snapshot.residents}
    ]
    if any(
        (not value.gpu_gib and value.host_gib is None)
        or (
            bool(value.gpu_gib)
            and (not selected or selected & dict(value.gpu_gib).keys())
        )
        for value in unbound
    ):
        return _decision(
            "wait", request, "a conflicting load is already reserved", resident=target
        )
    exclusive_others = [
        item
        for item in others
        if exclusive
        or _memory(item.configuration).get("exclusivity", "none") != "none"
        or not _scope(item.configuration)
    ]
    if exclusive_others:
        busy = [
            item
            for item in exclusive_others
            if item.active_requests or item.state in _TRANSITIONAL
        ]
        if busy:
            return _decision(
                "wait", request, "exclusive GPU scope is occupied", resident=target
            )
        return _decision(
            "stop",
            request,
            "exclusive execution requires an empty GPU scope",
            resident=exclusive_others[0],
        )
    usage, sharing = _usage(snapshot, request, target, peak)
    blocked = _blocked_gpus(snapshot, usage, selected)
    if unknown and not others:
        # A sole portable/unknown configuration may calibrate naturally.
        blocked = set()
    available_host = snapshot.host_available_gib
    for _, reservation in snapshot.reservations:
        if reservation.host_gib is not None and available_host is not None:
            available_host -= reservation.host_gib
    if not blocked:
        resume_host = (
            next(
                (
                    mode.resume.host_gib
                    for mode in target.offload_modes
                    if mode.name == target.offload_mode
                ),
                None,
            )
            if action == "resume"
            else None
        )
        if resume_host is not None and (
            available_host is None or resume_host > available_host
        ):
            return _decision(
                "wait",
                request,
                "resume requires additional host memory",
                resident=target,
            )
        current = dict(target.current.gpu_gib) if target else {}
        reservation = Resources(
            tuple(
                (
                    gpu,
                    None
                    if value is None or (target and current.get(gpu) is None)
                    else max(
                        0.0,
                        value
                        + (
                            _memory(request.configuration).get(
                                "sharing_margin_gib", 2.0
                            )
                            if sharing.get(gpu)
                            else 0.0
                        )
                        - current.get(gpu, 0.0),
                    ),
                )
                for gpu, value in sorted(peak.items())
            ),
            host_gib=resume_host,
        )
        return _decision(
            action,
            request,
            "projected memory fits" if not unknown else "exclusive calibration attempt",
            resident=target,
            reservation=reservation,
        )
    candidates = [
        item
        for item in others
        if not item.active_requests
        and item.state not in _TRANSITIONAL
        and (not _scope(item.configuration) or _scope(item.configuration) & blocked)
    ]
    if any(item.active_requests for item in others):
        removable = {item.instance_id for item in candidates}
        after_eviction = replace(
            snapshot,
            residents=tuple(
                item for item in snapshot.residents if item.instance_id not in removable
            ),
            reservations=tuple(
                (owner, value)
                for owner, value in snapshot.reservations
                if owner not in removable
            ),
        )
        minimum, _ = _usage(after_eviction, request, target, peak)
        if _blocked_gpus(after_eviction, minimum, selected):
            return _decision(
                "wait",
                request,
                "active work must drain before this request can fit",
                resident=target,
            )
    fallback = None
    for candidate in candidates:
        if candidate.state != "idle":
            continue
        modes = {mode.name: mode for mode in candidate.offload_modes}
        for name in candidate.configuration.get("offload_modes", ()):
            mode = modes.get(name)
            if (
                mode is None
                or mode.ineligible_reason
                or mode.retained.host_gib is None
                or available_host is None
                or mode.retained.host_gib > available_host
            ):
                continue
            retained = dict(mode.retained.gpu_gib)
            current = dict(candidate.current.gpu_gib)
            if not any(
                retained.get(gpu) is None
                or current.get(gpu) is None
                or retained[gpu] < current[gpu]
                for gpu in blocked & _scope(candidate.configuration)
            ):
                continue
            result = _decision(
                "offload",
                request,
                "offload an idle resident before admitting work",
                resident=candidate,
                mode=name,
                reservation=Resources(host_gib=mode.retained.host_gib),
            )
            projected, _ = _usage(
                snapshot,
                request,
                target,
                peak,
                replacement=(candidate.instance_id, mode.retained),
            )
            if not _blocked_gpus(snapshot, projected, selected):
                return result
            fallback = fallback or result
    if fallback:
        return fallback
    if candidates:
        return _decision(
            "stop",
            request,
            "idle resident still prevents the requested peak from fitting",
            resident=candidates[0],
        )
    return _decision(
        "wait",
        request,
        "memory is occupied by active work or a reserved transition",
        resident=target,
    )


# audit: purpose=scheduling.decide; effects=pure; role=shared-helper
def schedule(snapshot: ResourceSnapshot) -> tuple[Decision, ...]:
    """Return one executable action plus explanations for every other waiter.

    Fair mode holds overlapping newcomers behind the oldest pending request.
    Resident-first prioritizes ready instances; disjoint GPU scopes can progress
    in either mode. Admission reruns after reserving each returned action.
    """
    waiting = list(snapshot.waiting)
    if snapshot.policy == "resident-first":

        # audit: purpose=scheduling.queue; effects=pure; role=callback
        def rank(request):
            resident = _resident(snapshot, request)
            return (
                0
                if resident and resident.state in {"idle", "executing"}
                else 1
                if resident
                else 2
            )

        waiting.sort(key=rank)
    decisions, earlier = [], []
    action_taken = False
    for request in waiting:
        if snapshot.policy == "fair" and any(
            _overlap(request.configuration, item.configuration) for item in earlier
        ):
            decision = _decision(
                "wait", request, "an older conflicting request has priority"
            )
        else:
            decision = _evaluate(snapshot, request)
        if decision.action not in {"wait", "reject"}:
            if action_taken:
                decision = _decision(
                    "wait", request, "another resource decision is being reserved"
                )
            else:
                action_taken = True
        if decision.action != "reject":
            earlier.append(request)
        decisions.append(decision)
    return tuple(decisions)
