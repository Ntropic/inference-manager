"""Asynchronous request ownership shared by public API and backend gateways."""

from __future__ import annotations

import asyncio
import math
import threading
import uuid
from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace
from time import monotonic

from .backend import BackendBusyError, BackendError
from .contracts import (
    LifecycleEvent,
    RequestBinding,
    RequestNotification,
    ResidentSnapshot,
    Resources,
    mutable_copy,
)
from .resources import ReservationTarget, ResourceReader
from .runtime import read_json_object
from .scheduler import schedule


class RequestAdmission:
    # audit: purpose=request.admit; effects=state; role=internal
    def __init__(self, service):
        self.service = service
        self.backend = service.backend
        self._condition = asyncio.Condition()
        self._loop = None
        self._loop_thread = None
        self._loop_lock = threading.Lock()
        self._schedule_lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._driver = None
        self._transitions = {}
        self._transition_failures = {}
        self._cancelled_upstream = set()
        self.reader = ResourceReader(self.backend)
        self._last_snapshot = None
        self._resource_epoch = 0
        self.waiting = OrderedDict()
        self.owned = {}
        self.background = set()
        self.closing = False
        self._unsubscribe = self.backend.subscribe(self._event)

    # audit: purpose=state.observe; effects=pure; role=shared-helper
    @property
    def running(self):
        return self._loop is not None and self._loop.is_running()

    # audit: purpose=scheduling.queue; effects=state; role=shared-helper
    def attach_loop(self):
        loop = asyncio.get_running_loop()
        with self._loop_lock:
            if self.closing:
                raise BackendError("manager is shutting down")
            if self.running and self._loop is not loop:
                raise BackendError("admission already belongs to another event loop")
            self._loop = loop

    # audit: purpose=scheduling.queue; effects=state,unknown; role=adapter
    def run_sync(self, coroutine):
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is self._loop and current is not None:
            coroutine.close()
            raise BackendError("await admission directly on its event loop")
        try:
            with self._loop_lock:
                if not self.running:
                    if self.closing:
                        raise BackendError("manager is shutting down")
                    ready = threading.Event()

                    # audit: purpose=scheduling.queue; effects=state,unknown; role=callback
                    def run():
                        try:
                            with asyncio.Runner() as runner:
                                self._loop = runner.get_loop()
                                self._loop.call_soon(ready.set)
                                self._loop.run_forever()
                        finally:
                            ready.set()

                    self._loop_thread = threading.Thread(
                        target=run, name="inference-manager-admission", daemon=True
                    )
                    self._loop_thread.start()
                    ready.wait()
                    if not self.running:
                        raise BackendError("could not start admission event loop")
                future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        except BaseException:
            coroutine.close()
            raise
        return future.result()

    # audit: purpose=request.complete; effects=state,unknown; role=adapter
    def close_sync(self):
        with self._loop_lock:
            if not self.running:
                self.closing = True
                if self._unsubscribe:
                    self._unsubscribe()
                    self._unsubscribe = None
                return
        self.run_sync(self.close())
        if self._loop_thread:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._loop_thread.join()

    # audit: purpose=request.complete,scheduling.queue; effects=state,unknown; role=callback
    def _event(self, event):
        self._resource_epoch += 1
        if (
            isinstance(event, LifecycleEvent)
            and event.action == "load"
            and event.outcome == "started"
        ):
            entry = self.backend.residents[event.instance_id]
            for transition in tuple(self._transitions.values()):
                if (
                    transition["action"] == "load"
                    and transition["identity"] == entry.identity
                ):
                    transition["instance_id"] = entry.instance_id
        if isinstance(event, RequestNotification) and event.event in {
            "completed",
            "failed",
            "cancelled",
        }:
            self.owned.pop(event.binding.request_id, None)
            self._cancelled_upstream.discard(event.binding.request_id)
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._notify)

    # audit: purpose=scheduling.queue; effects=state,unknown; role=internal
    def _notify(self):
        self._wake.set()
        if (self.waiting or self._transitions) and (
            self._driver is None or self._driver.done()
        ):
            self._driver = asyncio.create_task(self._drive())

        # audit: purpose=scheduling.queue; effects=state; role=callback
        async def changed():
            async with self._condition:
                self._condition.notify_all()

        asyncio.create_task(changed())

    # audit: purpose=state.observe; effects=pure; role=shared-helper
    def configuration(self, instance_id):
        with self.backend._child_lock:
            entry = self.backend.residents[instance_id]
            return ResidentSnapshot(
                instance_id,
                entry.configuration,
                entry.identity,
                entry.state,
                entry.current,
            ).configuration

    # audit: purpose=state.observe; effects=pure; role=shared-helper
    def record(self, instance_id):
        with self.backend._child_lock:
            return deepcopy(self.backend.residents[instance_id].public_record)

    # audit: purpose=config.resolve,model.resolve; effects=filesystem,network,state,unknown; role=shared-helper
    async def resolve(self, selector):
        record = await asyncio.to_thread(self.service.request_record, selector)
        await asyncio.to_thread(self.service._ensure_cached, record)
        return await asyncio.to_thread(
            self.service.registry.resolve_configuration, record
        )

    # audit: purpose=config.resolve,identity.hash; effects=filesystem,network,process,state,unknown; role=internal
    async def _configuration(self, selector, configuration, control):
        if self.closing:
            raise BackendError("manager is shutting down")
        self.attach_loop()
        if not selector:
            selector, _ = await asyncio.to_thread(self.service.registry.current)
        if not selector:
            raise BackendError("select a configured model or service")
        if not control and not self.service.api_model_switching:
            current, _ = await asyncio.to_thread(self.service.registry.current)
            if current != selector or not self.backend.selected_instance_id:
                raise self.service.model_not_loaded(selector)
        configuration = (
            mutable_copy(configuration)
            if configuration
            else await self.resolve(selector)
        )
        identity = await asyncio.to_thread(
            self.backend.configuration_identity, configuration
        )
        return configuration, identity

    # audit: purpose=state.observe; effects=pure; role=internal
    def _resident(self, identity):
        matches = [
            entry
            for entry in self.backend.residents.values()
            if entry.identity == identity
        ]
        return next(
            (entry for entry in matches if entry.state != "failed"),
            next(iter(matches), None),
        )

    # audit: purpose=state.observe; effects=state; role=shared-helper
    def observe(self, selector):
        """Observe a live resident without resolving, loading or resuming anything."""
        with self.backend._child_lock:
            matches = [entry for entry in self.backend.residents.values()
                       if entry.configuration["name"] == selector
                       and not entry.launching
                       and entry.state in {"idle", "executing", "offloaded"}]
            selected = self.backend.selected_instance_id
            entry = next((entry for entry in matches if entry.instance_id == selected),
                         next(iter(matches), None))
            if entry is not None:
                return entry.instance_id
        raise self.service.model_not_loaded(selector)

    # audit: purpose=lifecycle.ready; effects=state,unknown; role=adapter
    async def _ready_result(self, instance_id, callback):
        if callback is None:
            return instance_id
        task = asyncio.create_task(asyncio.to_thread(callback, instance_id))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Selection already started: retain the scheduler lock until its
            # worker finishes, even if the HTTP client has disconnected.
            await asyncio.gather(task, return_exceptions=True)
            raise

    # audit: purpose=lifecycle.manage,request.admit; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    async def ensure(
        self,
        selector,
        *,
        configuration=None,
        resume=False,
        control=False,
        on_ready=None,
    ):
        configuration, identity = await self._configuration(
            selector, configuration, control
        )
        async with self._schedule_lock:
            with self.backend._child_lock:
                entry = self._resident(identity)
                ready = (
                    entry
                    and not entry.launching
                    and entry.state in {"idle", "executing", "offloaded"}
                    and (not resume or entry.state != "offloaded")
                    and not any(
                        transition["instance_id"] == entry.instance_id
                        for transition in tuple(self._transitions.values())
                    )
                )
                instance_id = entry.instance_id if ready else None
            if instance_id:
                return await self._ready_result(instance_id, on_ready)
        return await self._enqueue(
            configuration,
            identity,
            "control" if resume else "observation",
            on_ready=on_ready,
        )

    # audit: purpose=request.admit; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    async def acquire(self, selector, kind="inference", configuration=None):
        configuration, identity = await self._configuration(
            selector, configuration, False
        )
        return await self._enqueue(configuration, identity, kind)

    # audit: purpose=scheduling.queue; effects=state,unknown; role=internal
    async def _enqueue(self, configuration, identity, kind, *, on_ready=None):
        request_id = uuid.uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self.waiting[request_id] = {
            "configuration": configuration,
            "identity": identity,
            "kind": kind,
            "instance_id": None,
            "future": future,
            "reason": "awaiting resources",
            "on_ready": on_ready,
        }
        self._notify()
        try:
            return await future
        finally:
            self.waiting.pop(request_id, None)
            self._notify()

    # audit: purpose=memory.measure,state.observe; effects=filesystem,process,state,unknown; role=internal
    def _snapshot(self):
        with self.backend._child_lock:
            waiting = []
            blocked = []
            for request_id, item in tuple(self.waiting.items()):
                if item.get("retry_at", 0) > self._loop.time():
                    blocked.append((request_id, item["reason"]))
                entry = self._resident(item["identity"])
                item["instance_id"] = entry.instance_id if entry else None
                if any(
                    t["action"] == "load" and t["identity"] == item["identity"]
                    for t in tuple(self._transitions.values())
                ):
                    item["reason"] = "backend is starting"
                waiting.append(
                    RequestBinding(
                        request_id,
                        entry.instance_id if entry else "",
                        item["configuration"],
                        item["identity"],
                        item["kind"],
                    )
                )
            targets = tuple(
                ReservationTarget(key, value["instance_id"], value["target"])
                for key, value in tuple(self._transitions.items())
            )
            policy = next(
                (
                    item["configuration"].get("scheduling_policy", "fair")
                    for item in tuple(self.waiting.values())
                ),
                "fair",
            )
        snapshot = self.reader.snapshot(tuple(waiting), targets, policy)
        residents = []
        for entry in snapshot.residents:
            transition = next(
                (
                    item
                    for item in tuple(self._transitions.values())
                    if item["instance_id"] == entry.instance_id
                ),
                None,
            )
            if transition and entry.state not in {
                "starting",
                "offloading",
                "resuming",
                "stopping",
            }:
                entry = replace(
                    entry,
                    state={
                        "load": "starting",
                        "offload": "offloading",
                        "resume": "resuming",
                        "stop": "stopping",
                    }[transition["action"]],
                )
            failures = self._transition_failures.get(entry.instance_id, {})
            if failures:
                entry = replace(
                    entry,
                    offload_modes=tuple(
                        mode
                        for mode in entry.offload_modes
                        if mode.name not in failures
                    ),
                )
            residents.append(entry)
        return replace(snapshot, residents=tuple(residents), blocked=tuple(blocked))

    # audit: purpose=scheduling.queue,request.admit; effects=filesystem,network,process,state,gpu,terminal,unknown; role=callback
    async def _drive(self):
        try:
            while self.waiting or self._transitions:
                self._wake.clear()
                progressed = False
                async with self._schedule_lock:
                    if self.closing:
                        for item in tuple(self.waiting.values()):
                            if not item["future"].done():
                                item["future"].set_exception(
                                    BackendError("manager is shutting down")
                                )
                        self.waiting.clear()
                    if self.waiting:
                        epoch = self._resource_epoch
                        selected_name, selected_record = await asyncio.to_thread(
                            self.service.registry.current
                        )
                        selected_selector = (selected_record or {}).get('selector') or selected_name
                        snapshot = await asyncio.to_thread(self._snapshot)
                        completion = None
                        with self.backend._child_lock:
                            if epoch != self._resource_epoch:
                                continue  # A native transition changed the snapshot while reading telemetry.
                            self._last_snapshot = snapshot
                            for decision in schedule(snapshot):
                                item = self.waiting.get(decision.request_id)
                                if item is None or item["future"].done():
                                    continue
                                item["reason"] = decision.reason
                                if decision.action == "reject":
                                    self.waiting.pop(decision.request_id, None)
                                    if not item["future"].done():
                                        item["future"].set_exception(
                                            BackendError(decision.reason)
                                        )
                                    progressed = True
                                elif decision.action == "infer":
                                    if item["kind"] in {"inference", "job"}:
                                        if (
                                            self.backend.selected_instance_id is None
                                            and selected_selector == item['configuration']['name']
                                        ):
                                            self.backend.select_instance(decision.instance_id)
                                        result = self.backend.bind_request(
                                            decision.instance_id,
                                            decision.request_id,
                                            kind=item["kind"],
                                        )
                                        self.owned[result.request_id] = result
                                        self.waiting.pop(decision.request_id, None)
                                        item["future"].set_result(result)
                                    else:
                                        completion = (
                                            decision.request_id,
                                            item,
                                            decision.instance_id,
                                        )
                                    progressed = True
                                elif decision.action != "wait":
                                    resident = next(
                                        (
                                            entry
                                            for entry in snapshot.residents
                                            if entry.instance_id == decision.instance_id
                                        ),
                                        None,
                                    )
                                    current = (
                                        dict(resident.current.gpu_gib)
                                        if resident
                                        else {}
                                    )
                                    target = Resources(
                                        tuple(
                                            (
                                                gpu,
                                                None
                                                if value is None
                                                else value + (current.get(gpu) or 0.0),
                                            )
                                            for gpu, value in decision.reservation.gpu_gib
                                        ),
                                        decision.reservation.host_gib,
                                    )
                                    self._begin_transition(
                                        decision.request_id,
                                        item,
                                        decision.action,
                                        decision.instance_id,
                                        decision.offload_mode,
                                        target,
                                    )
                                    progressed = True
                        if completion:
                            request_id, item, instance_id = completion
                            try:
                                result = await self._ready_result(
                                    instance_id, item["on_ready"]
                                )
                                if not item["future"].done():
                                    item["future"].set_result(result)
                            except Exception as exc:  # noqa: BLE001 - one control failure must not reject unrelated waiters.
                                if not item["future"].done():
                                    item["future"].set_exception(exc)
                            finally:
                                self.waiting.pop(request_id, None)
                if progressed:
                    continue
                try:
                    # Capacity retries run only while requests wait; they never
                    # update calibration profiles or start a permanent monitor.
                    await asyncio.wait_for(self._wake.wait(), timeout=1.0)
                except TimeoutError:
                    pass
        except Exception as exc:  # noqa: BLE001 - fail waiting clients if snapshot construction fails.
            for item in tuple(self.waiting.values()):
                if not item["future"].done():
                    item["future"].set_exception(BackendError(str(exc)))
            self.waiting.clear()
        finally:
            async with self._condition:
                self._condition.notify_all()

    # audit: purpose=lifecycle.manage; effects=filesystem,network,process,state,gpu,terminal,unknown; role=internal
    def _begin_transition(self, request_id, item, action, instance_id, mode, target):
        key = uuid.uuid4().hex
        transition = {
            "request_id": request_id,
            "configuration": item["configuration"],
            "identity": item["identity"],
            "action": action,
            "instance_id": instance_id,
            "mode": mode,
            "target": target,
            "control": item.get("control", False),
        }
        # Unbound reservation keys match the waiting request. Once the load
        # event supplies an instance ID, the reader groups its target by owner.
        self._resource_epoch += 1
        self._transitions[request_id if action == "load" else key] = transition
        key = request_id if action == "load" else key
        return self.upstream_task(self._transition(key, transition))

    # audit: purpose=lifecycle.manage,lifecycle.offload,lifecycle.resume,process.stop; effects=filesystem,network,process,state,gpu,terminal,unknown; role=callback
    async def _transition(self, key, transition):
        instance_id = transition["instance_id"]
        action = transition["action"]
        try:
            if action == "load":
                timeout = float(transition["configuration"].get("environment", {}).get(
                    "INFERENCE_MANAGER_STARTUP_TIMEOUT", "3600"))
                if not math.isfinite(timeout) or timeout < 0:
                    raise ValueError("INFERENCE_MANAGER_STARTUP_TIMEOUT must be finite and nonnegative (0 disables it)")
                instance_id = await self.backend.start(transition["configuration"])
                transition["instance_id"] = instance_id
                deadline = monotonic() + timeout if timeout else None
                while not await self.backend.ready(instance_id):
                    if self.backend.residents[instance_id].state == "failed":
                        raise BackendError("backend failed during startup")
                    if deadline is not None and monotonic() >= deadline:
                        raise BackendError("backend readiness timed out")
                    await asyncio.sleep(0.1)
            elif action == "resume":
                await self.backend.resume(instance_id)
            elif action == "offload":
                await self.backend.offload(instance_id, transition["mode"])
            else:
                await self.backend.stop(instance_id)
                self._transition_failures.pop(instance_id, None)
        except Exception as exc:
            instance_id = transition["instance_id"] or instance_id
            self._transition_failures.setdefault(instance_id, {})[
                transition["mode"] or action
            ] = str(exc)
            if transition["control"]:
                raise
            if action in {"load", "resume"}:
                failed = [
                    (key, item) for key, item in tuple(self.waiting.items())
                    if item["identity"] == transition["identity"]
                ]
                entry = self.backend.residents.get(instance_id)
                status = (
                    await asyncio.to_thread(read_json_object, entry.status_path)
                    if entry else {}
                )
                error = BackendError(str(status.get("fatal_error") or exc))
                error.launch_status = status
                if action == "load" and instance_id in self.backend.residents:
                    try:
                        await self.backend.stop(instance_id)
                    except BackendError:
                        pass  # Failed cleanup retains the resident and its allocation.
                for waiter_id, item in failed:
                    self.waiting.pop(waiter_id, None)
                    if not item["future"].done():
                        item["future"].set_exception(error)
            if action == "stop":
                item = self.waiting.get(transition["request_id"])
                if item:
                    item["reason"] = str(exc)
                    item["retry_at"] = asyncio.get_running_loop().time() + 1.0
        finally:
            self._transitions.pop(key, None)
            self._resource_epoch += 1
            self._notify()

    # audit: purpose=lifecycle.offload,process.stop; effects=filesystem,network,process,state,gpu,terminal,unknown; role=shared-helper
    async def control(self, instance_id, action, mode=None):
        if action not in {"offload", "stop"}:
            raise BackendError("unsupported lifecycle control")
        self.attach_loop()
        async with self._schedule_lock:
            with self.backend._child_lock:
                entry = self.backend.residents[instance_id]
                if any(
                    item["instance_id"] == instance_id
                    for item in tuple(self._transitions.values())
                ):
                    raise BackendBusyError("resident already has a pending transition")
                if entry.requests:
                    raise BackendBusyError("backend has active requests")
                item = {
                    "configuration": entry.configuration,
                    "identity": entry.identity,
                    "control": True,
                }
                task = self._begin_transition(
                    uuid.uuid4().hex,
                    item,
                    action,
                    instance_id,
                    mode,
                    Resources(host_gib=0.0),
                )
        await asyncio.shield(task)

    # audit: purpose=memory.profile; effects=filesystem,process,state,unknown; role=shared-helper
    async def reset_memory(self, identity):
        self.attach_loop()
        async with self._schedule_lock:

            # audit: purpose=memory.profile; effects=filesystem,process,state,unknown; role=callback
            def reset():
                with self.backend._child_lock:
                    entries = [
                        entry
                        for entry in self.backend.residents.values()
                        if entry.identity == identity
                    ]
                    if any(
                        entry.state != "idle"
                        or entry.requests
                        or any(
                            item["instance_id"] == entry.instance_id
                            for item in tuple(self._transitions.values())
                        )
                        for entry in entries
                    ):
                        raise BackendBusyError(
                            "recalibration requires an idle resident"
                        )
                    if entries:
                        return {
                            entry.instance_id: self.backend.calibration.recalibrate(
                                entry.instance_id
                            )
                            for entry in entries
                        }
                    self.backend.memory.reset(identity)
                    return {}

            result = await asyncio.to_thread(reset)
            self._resource_epoch += 1
            self._notify()
            return result

    # audit: purpose=state.observe; effects=pure; role=shared-helper
    def status(self):
        with self.backend._child_lock:
            return {
                "waiting": [
                    {
                        "request_id": key,
                        "name": item["configuration"]["name"],
                        "identity": item["identity"].key(),
                        "instance_id": item["instance_id"],
                        "kind": item["kind"],
                        "reason": item["reason"],
                    }
                    for key, item in tuple(self.waiting.items())
                ],
                "running": [
                    {
                        "request_id": key,
                        "name": item.configuration["name"],
                        "instance_id": item.instance_id,
                        "kind": item.kind,
                        "state": "cancel_requested"
                        if key in self._cancelled_upstream
                        else "running",
                    }
                    for key, item in tuple(self.owned.items())
                ],
                "reservations": [
                    {
                        "request_id": item["request_id"],
                        "instance_id": item["instance_id"],
                        "action": item["action"],
                        "mode": item["mode"],
                        "gpu_gib": dict(item["target"].gpu_gib),
                        "host_gib": item["target"].host_gib,
                    }
                    for item in tuple(self._transitions.values())
                ],
            }

    # audit: purpose=request.complete; effects=filesystem,process,state,terminal,unknown; role=shared-helper
    def submitted(self, binding, job_id=None):
        del job_id
        with self.backend._child_lock:
            if binding.request_id in self.owned:
                self.backend.request_event(binding.request_id, "submitted")

    # audit: purpose=request.complete; effects=filesystem,process,state,terminal,unknown; role=shared-helper
    def complete(self, binding, success=True):
        with self.backend._child_lock:
            if binding.request_id in self.owned:
                self.backend.request_event(
                    binding.request_id, "completed" if success else "failed"
                )

    # audit: purpose=request.complete; effects=filesystem,process,state,terminal,unknown; role=shared-helper
    def cancel_requested(self, binding):
        with self.backend._child_lock:
            if binding.request_id in self.owned:
                self._cancelled_upstream.add(binding.request_id)
                self.backend.request_event(binding.request_id, "cancel_requested")

    # audit: purpose=request.complete; effects=state,unknown; role=shared-helper
    def upstream_task(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.background.add(task)

        # audit: purpose=request.complete; effects=state,unknown; role=callback
        def finished(done):
            self.background.discard(done)
            if not done.cancelled():
                done.exception()  # Retrievable by the caller; do not emit an unhandled-task warning.
            self._notify()

        task.add_done_callback(finished)
        return task

    # audit: purpose=request.complete; effects=filesystem,network,process,state,terminal,unknown; role=shared-helper
    def track_job(self, binding, job_id):
        # audit: purpose=request.complete; effects=filesystem,network,process,state,terminal,unknown; role=callback
        async def follow():
            plugin = self.service.backends[binding.configuration["backend"]]
            while binding.request_id in self.owned:
                try:
                    state = await asyncio.to_thread(
                        plugin.job_status,
                        self.backend.backend_url(binding.instance_id),
                        self.backend.auth_headers(),
                        job_id,
                    )
                except Exception:  # noqa: BLE001 - a broken plugin does not prove execution stopped.
                    state = "unknown"
                if state in {"succeeded", "failed"}:
                    self.complete(binding, success=state == "succeeded")
                    return
                await asyncio.sleep(0.25)

        return self.upstream_task(follow())

    # audit: purpose=request.complete; effects=state,unknown; role=shared-helper
    async def close(self):
        self.closing = True
        self._notify()
        async with self._condition:
            self._condition.notify_all()
            await self._condition.wait_for(
                lambda: not self.background and not self.owned and not self.waiting
            )
        if self._driver:
            await self._driver
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None
