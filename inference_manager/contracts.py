"""Shared configuration, lifecycle events and scheduler value types."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, Literal, NotRequired, TypedDict

RequestKind = Literal["inference", "job", "observation", "control"]
WorkState = Literal["queued", "running", "succeeded", "failed", "unknown"]
ResidentState = Literal[
    "starting",
    "idle",
    "executing",
    "offloading",
    "offloaded",
    "resuming",
    "stopping",
    "failed",
]
RequestEvent = Literal[
    "admitted",
    "submitted",
    "completed",
    "failed",
    "cancel_requested",
    "cancelled",
]
Action = Literal["load", "infer", "offload", "resume", "stop", "wait", "reject"]


class MemoryPolicy(TypedDict):
    """Explicit GiB estimates overlay learned values per state and stable GPU ID.

    Missing estimates may be learned; None explicitly means unknown, not zero.
    require_explicit_budget is a plugin capability, not an overridable preference.
    """

    estimates: Mapping[str, Mapping[str, float | None]]
    service_budget_gib: Mapping[str, float]
    require_explicit_budget: bool
    sharing_margin_gib: float
    calibration_operations: int
    exclusivity: Literal["none", "gpu", "manager"]
    concurrency: int | None


class ResolvedConfiguration(TypedDict):
    """Effective values after inheritance; paths absolute, mode names opaque.

    Offloaded/resume estimates use state names qualified by the plugin mode.
    Source, runtime, storage and workflow paths belong in paths. GPU IDs are
    stable identifiers, independently of the backend's native parallelism args.
    """

    name: str
    backend: str
    load_target: str | None
    args: Mapping[str, Any]
    paths: Mapping[str, str]
    environment: Mapping[str, str]
    gpu_ids: tuple[str, ...]
    offload_modes: tuple[str, ...]
    memory: MemoryPolicy
    scheduling_policy: Literal["fair", "resident-first"]
    backend_options: NotRequired[Mapping[str, Any]]
    served_names: NotRequired[tuple[str, ...]]
    artifacts: NotRequired[Mapping[str, Any]]


@dataclass(frozen=True)
class ConfigurationIdentity:
    """Content identities supplied by resolvers, not paths or process IDs.

    configuration_digest covers effective settings excluding private ports;
    installation_digest covers the backend runtime and plugin implementation.
    checkpoint_digests includes explicit dependencies; patch_digest includes
    selected entrypoints, helpers and assets. Collecting these is stage 2/6 work.
    """

    configuration_digest: str
    checkpoint_digests: tuple[str, ...]
    installation_digest: str
    gpu_identities: tuple[str, ...]
    patch_digest: str

    # audit: purpose=identity.hash; effects=pure; role=shared-helper
    def key(self) -> str:
        data = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()


# audit: purpose=data.transform; effects=pure; role=internal
def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


# audit: purpose=data.transform; effects=pure; role=shared-helper
def mutable_copy(value: Any) -> Any:
    """Copy a frozen contract snapshot back into native JSON containers."""
    if isinstance(value, Mapping):
        return {key: mutable_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [mutable_copy(item) for item in value]
    return value


@dataclass(frozen=True)
class RequestBinding:
    """Owned until upstream completion, including after client disconnection.

    Submission is not completion. cancel_requested is not cancelled until the
    upstream confirms it has stopped. Observation connections own no workload.
    """

    request_id: str
    instance_id: str
    configuration: ResolvedConfiguration
    identity: ConfigurationIdentity
    kind: RequestKind = "inference"

    # audit: purpose=data.transform; effects=state; role=internal
    def __post_init__(self) -> None:
        object.__setattr__(self, "configuration", _freeze(self.configuration))


@dataclass(frozen=True)
class Resources:
    """Per-GPU GiB estimates; absent IDs and None are unknown, zero is explicit."""

    gpu_gib: tuple[tuple[str, float | None], ...] = ()
    host_gib: float | None = None


@dataclass(frozen=True)
class LifecycleEvent:
    instance_id: str
    action: Action
    state: ResidentState
    previous_state: ResidentState | None
    outcome: Literal["started", "confirmed", "failed"]
    current: Resources = Resources()
    error: str | None = None
    timestamp: float = field(default_factory=time.monotonic)
    offload_mode: str | None = None


@dataclass(frozen=True)
class RequestNotification:
    binding: RequestBinding
    event: RequestEvent
    error: str | None = None
    timestamp: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class OffloadMode:
    """Plugin-owned eligibility and estimates; unknown resources stay unknown."""

    name: str
    retained: Resources
    resume: Resources
    ineligible_reason: str | None = None


@dataclass(frozen=True)
class GPUState:
    gpu_id: str
    total_gib: float
    external_gib: float | None


@dataclass(frozen=True)
class ResidentSnapshot:
    instance_id: str
    configuration: ResolvedConfiguration
    identity: ConfigurationIdentity
    state: ResidentState
    current: Resources
    offload_modes: tuple[OffloadMode, ...] = ()
    active_requests: int = 0
    offload_mode: str | None = None

    # audit: purpose=data.transform; effects=state; role=internal
    def __post_init__(self) -> None:
        object.__setattr__(self, "configuration", _freeze(self.configuration))


@dataclass(frozen=True)
class ResourceSnapshot:
    """Resident current allocations and incremental transition reservations.

    Reservations contain only additional memory above each resident's current
    allocation, including its sharing margin. A future release never subtracts
    from current usage until confirmed. Active allocation is counted per busy
    instance, not once per request. External allocations exclude managed ones.
    """

    gpus: tuple[GPUState, ...]
    host_available_gib: float | None
    residents: tuple[ResidentSnapshot, ...]
    waiting: tuple[RequestBinding, ...]
    reservations: tuple[tuple[str, Resources], ...]
    policy: Literal["fair", "resident-first"] = "fair"
    # Executor retry/cooldown reasons retain their request's place in the queue.
    blocked: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Decision:
    """A requested transition and its incremental reservation, as above."""

    action: Action
    reason: str
    reservation: Resources
    request_id: str | None = None
    instance_id: str | None = None
    offload_mode: str | None = None
