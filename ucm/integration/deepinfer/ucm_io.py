"""OptIO bounded asynchronous write queue, backpressure, cancel/quarantine, and WaitHandle.

Normative reference: PRD_UCM_DeepInfer_Adaptation_v1.3.md FR-04.3/FR-04.4 & Appendix A.5.
Strict release ordering red line on cancel/completion:
  1. Wait for associated DMA EventHandle completion (NEVER release HostBuffer before DMA done)
  2. Complete storage IO (skipped if DMA timed out / errored / task cancelled before IO)
  3. Release HostBuffers back to CacheAdapter
  4. Release request pins
  5. Mark WaitHandle complete
"""

from __future__ import annotations

import collections
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from ucm.integration.deepinfer.spi import EventHandle, HostBuffer, WaitHandle
from ucm.integration.deepinfer.ucm_cache_adapter import CacheAdapter

MAX_TRACKED_HISTORY = 4096


@dataclass
class _WriteTask:
    task_id: str
    request_id: str
    io_fn: Callable[[], dict[str, Any]]
    event: Optional[EventHandle]
    host_buffers: list[HostBuffer]
    on_done: Optional[Callable[[bool, dict[str, Any], Optional[BaseException]], None]] = None
    cancelled_before_start: bool = False
    quarantined: bool = False
    order_log: list[str] = field(default_factory=list)


class OptIO:
    """Bounded async optional-cache write engine with drop_write/block backpressure and quarantine."""

    def __init__(
        self,
        cache_adapter: CacheAdapter,
        *,
        async_store: bool = True,
        max_pending: int = 64,
        timeout_ms: int = 5000,
        backpressure_policy: str = "drop_write",
        num_workers: int = 1,
    ) -> None:
        self.cache_adapter = cache_adapter
        self.async_store = bool(async_store)
        self.max_pending = max(1, int(max_pending))
        self.timeout_s = max(0.001, float(timeout_ms) / 1000.0)
        self.backpressure_policy = backpressure_policy

        self._cond = threading.Condition()
        self._queue: collections.deque[_WriteTask] = collections.deque()
        self._inflight: dict[str, _WriteTask] = {}
        self._cancelled_reqs: collections.OrderedDict[str, bool] = collections.OrderedDict()
        self._cancel_waiters: dict[str, list[tuple[WaitHandle, Optional[Callable[[], None]]]]] = {}
        self._req_completion_order: collections.OrderedDict[str, list[str]] = collections.OrderedDict()
        self._closed = False

        self.backpressure_drops: int = 0
        self.completed_writes: int = 0
        self.failed_writes: int = 0

        self._workers: list[threading.Thread] = []
        if self.async_store:
            for idx in range(max(1, num_workers)):
                t = threading.Thread(target=self._worker_loop, name=f"ucm-optio-{idx}", daemon=True)
                t.start()
                self._workers.append(t)

    @property
    def pending_writes(self) -> int:
        with self._cond:
            return len(self._queue) + len(self._inflight)

    @property
    def quarantined_tasks(self) -> int:
        with self._cond:
            return sum(1 for t in self._inflight.values() if t.quarantined)

    def _record_order_locked(self, request_id: str, events: Sequence[str]) -> None:
        if not events:
            return
        hist = self._req_completion_order.get(request_id)
        if hist is None:
            hist = []
            self._req_completion_order[request_id] = hist
        hist.extend(events)
        self._req_completion_order.move_to_end(request_id)
        while len(self._req_completion_order) > MAX_TRACKED_HISTORY:
            self._req_completion_order.popitem(last=False)

    def _mark_cancelled_locked(self, request_id: str) -> None:
        self._cancelled_reqs[request_id] = True
        self._cancelled_reqs.move_to_end(request_id)
        while len(self._cancelled_reqs) > MAX_TRACKED_HISTORY:
            self._cancelled_reqs.popitem(last=False)

    def clear_request(self, request_id: str) -> None:
        """Evict per-request tracking state once a request is finalized or reused."""
        with self._cond:
            if self._has_active_tasks_locked(request_id):
                return
            self._cancelled_reqs.pop(request_id, None)
            self._req_completion_order.pop(request_id, None)

    def get_completion_order(self, request_id: str) -> list[str]:
        with self._cond:
            return list(self._req_completion_order.get(request_id, []))

    def _release_buffers(self, buffers: Sequence[HostBuffer], order_log: list[str]) -> None:
        for buf in buffers:
            self.cache_adapter.release_host_buffer(buf)
        if buffers:
            order_log.append("buffer_released")

    def _quarantine_until_dma_done_locked(self, task: _WriteTask, *, reason: str, count_failed: bool = False) -> None:
        """Keep task in `_inflight` (quarantined) until its DMA event finishes, then release buffers & notify waiters."""
        task.quarantined = True
        self._inflight[task.task_id] = task

        def _reaper() -> None:
            if task.event is not None:
                self.cache_adapter.wait_event(task.event, timeout=None)
                task.order_log.append("dma_done")
            self._release_buffers(task.host_buffers, task.order_log)
            if task.on_done is not None:
                try:
                    task.on_done(False, {}, TimeoutError(reason))
                except Exception:
                    pass
            with self._cond:
                self._inflight.pop(task.task_id, None)
                if count_failed:
                    self.failed_writes += 1
                self._record_order_locked(task.request_id, task.order_log)
                self._check_cancel_waiters_locked(task.request_id)
                self._cond.notify_all()

        t = threading.Thread(target=_reaper, name=f"ucm-quarantine-{task.task_id}", daemon=True)
        t.start()

    def _safe_drop_locked(self, task: _WriteTask, *, reason: str) -> None:
        """Release buffers immediately only if DMA event is already complete; else quarantine until DMA done."""
        if task.event is not None and not task.event.done():
            task.order_log.append(reason)
            self._quarantine_until_dma_done_locked(task, reason=reason, count_failed=False)
        else:
            if task.event is not None:
                task.order_log.append("dma_done")
            self._release_buffers(task.host_buffers, task.order_log)
            self._record_order_locked(task.request_id, task.order_log)

    def submit_write(
        self,
        request_id: str,
        io_fn: Callable[[], dict[str, Any]],
        *,
        event: Optional[EventHandle] = None,
        host_buffers: Sequence[HostBuffer] = (),
        on_done: Optional[Callable[[bool, dict[str, Any], Optional[BaseException]], None]] = None,
    ) -> bool:
        buf_list = list(host_buffers)
        task = _WriteTask(
            task_id=f"w-{uuid.uuid4().hex[:10]}",
            request_id=request_id,
            io_fn=io_fn,
            event=event,
            host_buffers=buf_list,
            on_done=on_done,
        )

        with self._cond:
            if self._closed or request_id in self._cancelled_reqs:
                self._safe_drop_locked(task, reason="dropped_closed_or_cancelled")
                return False

            if not self.async_store:
                self._inflight[task.task_id] = task
            else:
                if len(self._queue) + len(self._inflight) >= self.max_pending:
                    if self.backpressure_policy == "drop_write":
                        self.backpressure_drops += 1
                        self._safe_drop_locked(task, reason="backpressure_drop")
                        return False
                    # block policy: wait up to timeout_s
                    deadline = time.monotonic() + self.timeout_s
                    while (
                        not self._closed
                        and request_id not in self._cancelled_reqs
                        and len(self._queue) + len(self._inflight) >= self.max_pending
                    ):
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            self.backpressure_drops += 1
                            self._safe_drop_locked(task, reason="backpressure_timeout")
                            return False
                        self._cond.wait(timeout=rem)
                    if self._closed or request_id in self._cancelled_reqs:
                        self._safe_drop_locked(task, reason="dropped_closed_or_cancelled")
                        return False
                self._queue.append(task)
                self._cond.notify()
                return True

        # Synchronous execution path (async_store=False)
        self._execute_task(task)
        return True

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait(timeout=0.1)
                if not self._queue and self._closed:
                    return
                task = self._queue.popleft()
                if task.cancelled_before_start or task.request_id in self._cancelled_reqs:
                    self._safe_drop_locked(task, reason="cancelled_before_start")
                    self._check_cancel_waiters_locked(task.request_id)
                    self._cond.notify_all()
                    continue
                self._inflight[task.task_id] = task
            self._execute_task(task)

    def _execute_task(self, task: _WriteTask) -> None:
        result: dict[str, Any] = {}
        err: Optional[BaseException] = None
        ok = False
        dma_timed_out = False

        try:
            # 1. Wait for DMA event completion BEFORE storage IO & buffer release
            if task.event is not None:
                dma_ok = self.cache_adapter.wait_event(task.event, timeout=self.timeout_s)
                if not dma_ok:
                    # DMA still in-flight! Quarantine until DMA completes; DO NOT run IO or release buffers yet!
                    dma_timed_out = True
                    task.order_log.append("dma_timeout")
                    with self._cond:
                        self.backpressure_drops += 1
                        self._quarantine_until_dma_done_locked(task, reason="dma_timeout", count_failed=True)
                        self._cond.notify_all()
                    return
                task.order_log.append("dma_done")
                if task.event.error is not None:
                    err = task.event.error
                    task.order_log.append("dma_error")
                    ok = False
                else:
                    # 2. Execute storage IO (checking cancellation & timeout budget)
                    with self._cond:
                        cancelled_now = task.cancelled_before_start or task.request_id in self._cancelled_reqs
                    if cancelled_now:
                        task.order_log.append("cancelled_after_dma")
                        ok = False
                    else:
                        t_io = time.monotonic()
                        result = task.io_fn()
                        if (time.monotonic() - t_io) > self.timeout_s:
                            task.order_log.append("io_timeout")
                        task.order_log.append("io_done")
                        ok = True
            else:
                t_io = time.monotonic()
                result = task.io_fn()
                if (time.monotonic() - t_io) > self.timeout_s:
                    task.order_log.append("io_timeout")
                task.order_log.append("io_done")
                ok = True
        except BaseException as exc:
            err = exc
            task.order_log.append("io_error")
        finally:
            if dma_timed_out:
                return
            # 3. Release HostBuffers AFTER DMA + IO complete
            self._release_buffers(task.host_buffers, task.order_log)
            if task.on_done is not None:
                try:
                    task.on_done(ok, result, err)
                except Exception:
                    pass
            with self._cond:
                self._inflight.pop(task.task_id, None)
                if ok:
                    self.completed_writes += 1
                else:
                    self.failed_writes += 1
                self._record_order_locked(task.request_id, task.order_log)
                # 4 & 5. If request was cancelled and no more tasks remain, release pins & complete WaitHandle
                self._check_cancel_waiters_locked(task.request_id)
                self._cond.notify_all()

    def _has_active_tasks_locked(self, request_id: str) -> bool:
        if any(t.request_id == request_id and not t.cancelled_before_start for t in self._queue):
            return True
        if any(t.request_id == request_id for t in self._inflight.values()):
            return True
        return False

    def _check_cancel_waiters_locked(self, request_id: str) -> None:
        if self._has_active_tasks_locked(request_id):
            return
        waiters = self._cancel_waiters.pop(request_id, None)
        if not waiters:
            return
        for handle, release_pins_cb in waiters:
            if release_pins_cb is not None:
                try:
                    release_pins_cb()
                except Exception:
                    pass
                self._record_order_locked(request_id, ["pin_released"])
            handle.set_complete(result={"request_id": request_id, "cancelled": True})

    def cancel_request(
        self,
        request_id: str,
        *,
        release_pins_cb: Optional[Callable[[], None]] = None,
    ) -> WaitHandle:
        """Cancel queued writes and quarantine in-flight tasks for `request_id`.

        WaitHandle completes strictly after DMA -> IO -> Buffer release -> Pin release.
        Queued tasks whose DMA event is still incomplete are quarantined until DMA finishes.
        """
        handle = WaitHandle()
        with self._cond:
            self._mark_cancelled_locked(request_id)
            remaining: collections.deque[_WriteTask] = collections.deque()
            while self._queue:
                t = self._queue.popleft()
                if t.request_id == request_id:
                    t.cancelled_before_start = True
                    if t.event is not None and not t.event.done():
                        # NEVER release buffer before DMA event completes!
                        self._quarantine_until_dma_done_locked(t, reason="cancelled_queued_wait_dma", count_failed=False)
                    else:
                        if t.event is not None:
                            t.order_log.append("dma_done")
                        self._release_buffers(t.host_buffers, t.order_log)
                        self._record_order_locked(request_id, t.order_log)
                else:
                    remaining.append(t)
            self._queue = remaining

            # Mark any in-flight tasks as quarantined
            inflight_for_req = [t for t in self._inflight.values() if t.request_id == request_id]
            for t in inflight_for_req:
                t.quarantined = True

            if not self._has_active_tasks_locked(request_id):
                if release_pins_cb is not None:
                    try:
                        release_pins_cb()
                    except Exception:
                        pass
                    self._record_order_locked(request_id, ["pin_released"])
                handle.set_complete(result={"request_id": request_id, "cancelled": True})
            else:
                self._cancel_waiters.setdefault(request_id, []).append((handle, release_pins_cb))
            self._cond.notify_all()
        return handle

    def wait_request(self, request_id: str, *, wait_queued: bool = False, timeout: Optional[float] = None) -> bool:
        deadline = None if timeout is None else (time.monotonic() + timeout)
        with self._cond:
            while True:
                has_inflight = any(t.request_id == request_id for t in self._inflight.values())
                has_queued = wait_queued and any(t.request_id == request_id for t in self._queue)
                if not has_inflight and not has_queued:
                    return True
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return False
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait(timeout=0.05)

    def drain(self, timeout: Optional[float] = None) -> bool:
        """Wait until pending_writes == 0 and quarantined_tasks == 0."""
        deadline = None if timeout is None else (time.monotonic() + timeout)
        with self._cond:
            while self._queue or self._inflight:
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return False
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait(timeout=0.05)
            return True

    def close(self, timeout: float = 10.0) -> bool:
        drained = self.drain(timeout=timeout)
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        deadline = time.monotonic() + timeout
        for t in self._workers:
            rem = max(0.0, deadline - time.monotonic())
            t.join(timeout=rem)
        self._workers.clear()
        with self._cond:
            self._cancelled_reqs.clear()
            self._req_completion_order.clear()
        return drained
