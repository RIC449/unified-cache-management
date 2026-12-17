"""CacheAdapter layering & MockTransferStream (Appendix A.2 / U-P1-09).

All KV/State byte transfers, events, and bounded host buffers pass exclusively through
`CacheAdapter`. The connector never touches raw device tensors directly.
"""

from __future__ import annotations

import threading
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, Sequence

from ucm.integration.deepinfer.spi import EventHandle, HostBuffer


class CacheAdapter(ABC):
    """Appendix A.2 frozen adapter interface (Phase 1 Mock, Phase 2 NPU)."""

    @abstractmethod
    def capture_blocks(self, seq: Any, block_indices: Sequence[int]) -> bytes:
        ...

    @abstractmethod
    def restore_blocks(self, seq: Any, block_indices: Sequence[int], data: bytes) -> None:
        ...

    @abstractmethod
    def capture_state(self, seq: Any, boundary: int) -> bytes:
        ...

    @abstractmethod
    def restore_state(self, seq: Any, boundary: int, data: bytes) -> None:
        ...

    @abstractmethod
    def new_event(self) -> EventHandle:
        ...

    @abstractmethod
    def record_event(self, event: EventHandle) -> None:
        ...

    @abstractmethod
    def wait_event(self, event: EventHandle, timeout: Optional[float] = None) -> bool:
        ...

    @abstractmethod
    def allocate_host_buffer(self, size: int) -> HostBuffer:
        ...

    @abstractmethod
    def release_host_buffer(self, buffer: HostBuffer) -> None:
        ...

    @abstractmethod
    def cancel_pending(self) -> int:
        ...

    @property
    @abstractmethod
    def leaked_buffers(self) -> int:
        ...


class MockTransferStream:
    """Simulates an asynchronous D2H/H2D DMA stream with ordered event completion."""

    def __init__(self, *, dma_delay_s: float = 0.0) -> None:
        self.dma_delay_s = max(0.0, float(dma_delay_s))
        self._lock = threading.RLock()
        self._pending_ops: dict[str, tuple[EventHandle, threading.Event]] = {}
        self._threads: list[threading.Thread] = []
        self.completed_events: list[str] = []

    def enqueue(self, event: EventHandle, op: Optional[Callable[[], None]] = None) -> None:
        event.mark_recorded()
        if self.dma_delay_s <= 0.0:
            err: Optional[BaseException] = None
            try:
                if op is not None:
                    op()
            except BaseException as exc:
                err = exc
            event.mark_complete(error=err)
            with self._lock:
                self.completed_events.append(event.event_id)
            return

        cancel_flag = threading.Event()
        with self._lock:
            self._pending_ops[event.event_id] = (event, cancel_flag)

        def _worker() -> None:
            err: Optional[BaseException] = None
            cancelled = False
            try:
                cancelled = cancel_flag.wait(timeout=self.dma_delay_s)
                if cancelled:
                    err = RuntimeError("dma_cancelled")
                elif op is not None:
                    op()
            except BaseException as exc:
                err = exc
            finally:
                with self._lock:
                    self._pending_ops.pop(event.event_id, None)
                    self.completed_events.append(event.event_id)
                event.mark_complete(error=err)

        t = threading.Thread(target=_worker, daemon=True)
        with self._lock:
            self._threads.append(t)
        t.start()

    def cancel_pending(self) -> int:
        """Cancel not-yet-completed DMA ops on this mock stream and return count."""
        with self._lock:
            items = list(self._pending_ops.items())
            self._pending_ops.clear()
        count = 0
        for _ev_id, (_ev, cancel_flag) in items:
            if not cancel_flag.is_set():
                cancel_flag.set()
                count += 1
        return count

    def join_all(self, timeout: float = 5.0) -> None:
        with self._lock:
            threads = list(self._threads)
        deadline = time.monotonic() + timeout
        for t in threads:
            rem = max(0.0, deadline - time.monotonic())
            t.join(timeout=rem)


class MockCacheAdapter(CacheAdapter):
    """Phase 1 CPU mock CacheAdapter wrapping `MockCacheEngine` with bounded HostBuffer pool."""

    def __init__(
        self,
        cache_engine: Any,
        cache_config: Any,
        *,
        max_pool_bytes: int = 256 * 1024 * 1024,
        dma_delay_s: float = 0.0,
        record_trace: bool = True,
    ) -> None:
        self.cache_engine = cache_engine
        self.cache_config = cache_config
        self.max_pool_bytes = max(1024, int(max_pool_bytes))
        self.stream = MockTransferStream(dma_delay_s=dma_delay_s)
        self.record_trace = record_trace
        self._lock = threading.RLock()
        self._allocated: dict[str, HostBuffer] = {}
        self._allocated_bytes = 0
        self.call_trace: list[tuple[str, dict[str, Any]]] = []
        self.event_order: list[str] = []

    def _trace(self, op: str, **info: Any) -> None:
        if self.record_trace:
            with self._lock:
                self.call_trace.append((op, info))

    @property
    def bytes_per_block(self) -> int:
        val = getattr(self.cache_engine, "kv_bytes_per_block", None)
        if val is None:
            val = getattr(self.cache_config, "bytes_per_block", 1024)
        return int(val)

    @property
    def state_bytes(self) -> int:
        val = getattr(self.cache_engine, "state_bytes", None)
        if val is None:
            val = getattr(self.cache_config, "bytes_of_state_per_seqs", 256)
        return int(val)

    def capture_blocks(self, seq: Any, block_indices: Sequence[int]) -> bytes:
        sorted_indices = sorted(int(i) for i in block_indices)
        self._trace("capture_blocks", request_id=getattr(seq, "request_id", ""), block_indices=sorted_indices)
        chunks = [self.cache_engine.capture_block(seq, idx) for idx in sorted_indices]
        return b"".join(chunks)

    def restore_blocks(self, seq: Any, block_indices: Sequence[int], data: bytes) -> None:
        sorted_indices = sorted(int(i) for i in block_indices)
        self._trace("restore_blocks", request_id=getattr(seq, "request_id", ""), block_indices=sorted_indices, size=len(data))
        bsize = self.bytes_per_block
        expected = len(sorted_indices) * bsize
        if len(data) != expected:
            raise ValueError(f"restore_blocks size mismatch: got {len(data)}, expected {expected}")
        for pos, idx in enumerate(sorted_indices):
            chunk = data[pos * bsize : (pos + 1) * bsize]
            self.cache_engine.restore_block(seq, idx, chunk)

    def capture_state(self, seq: Any, boundary: int) -> bytes:
        self._trace("capture_state", request_id=getattr(seq, "request_id", ""), boundary=int(boundary))
        return bytes(self.cache_engine.state_at(seq, int(boundary)))

    def restore_state(self, seq: Any, boundary: int, data: bytes) -> None:
        self._trace("restore_state", request_id=getattr(seq, "request_id", ""), boundary=int(boundary), size=len(data))
        self.cache_engine.restore_state(seq, int(boundary), data)

    def new_event(self) -> EventHandle:
        eid = f"evt-{uuid.uuid4().hex[:10]}"
        ev = EventHandle(event_id=eid)
        self._trace("new_event", event_id=eid)
        return ev

    def record_event(self, event: EventHandle) -> None:
        self._trace("record_event", event_id=event.event_id)
        with self._lock:
            self.event_order.append(f"record:{event.event_id}")
        self.stream.enqueue(event)

    def wait_event(self, event: EventHandle, timeout: Optional[float] = None) -> bool:
        ok = event.wait(timeout=timeout)
        self._trace("wait_event", event_id=event.event_id, completed=ok)
        if ok:
            with self._lock:
                self.event_order.append(f"wait:{event.event_id}")
        return ok

    def allocate_host_buffer(self, size: int) -> HostBuffer:
        size = max(0, int(size))
        with self._lock:
            if self._allocated_bytes + size > self.max_pool_bytes:
                raise MemoryError(
                    f"MockCacheAdapter host buffer pool exhausted: used={self._allocated_bytes}, req={size}, max={self.max_pool_bytes}"
                )
            bid = f"buf-{uuid.uuid4().hex[:10]}"
            buf = HostBuffer(buffer_id=bid, size=size, data=bytearray(size), released=False)
            self._allocated[bid] = buf
            self._allocated_bytes += size
        self._trace("allocate_host_buffer", buffer_id=bid, size=size)
        return buf

    def release_host_buffer(self, buffer: HostBuffer) -> None:
        with self._lock:
            if buffer.released:
                return
            buffer.released = True
            popped = self._allocated.pop(buffer.buffer_id, None)
            if popped is not None:
                self._allocated_bytes = max(0, self._allocated_bytes - popped.size)
        self._trace("release_host_buffer", buffer_id=buffer.buffer_id, size=buffer.size)

    def cancel_pending(self) -> int:
        count = self.stream.cancel_pending()
        self._trace("cancel_pending", cancelled=count)
        return count

    @property
    def leaked_buffers(self) -> int:
        with self._lock:
            return len(self._allocated)

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return self._allocated_bytes
