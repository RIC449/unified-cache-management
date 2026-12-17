"""Phase 2 NPU/GPU CacheAdapter wrapping DeepInfer's real `CacheEngine.gpu_blocks` (U-P2 / Appendix A.2).

Supports:
- Ascend 950 (`torch_npu`, device type `"npu"` or `"cuda"` via `transfer_to_npu`)
- NVIDIA CUDA (`torch.cuda`, device type `"cuda"`)
- CPU PyTorch tensors / NumPy / bytearray duck-typed block pools for local verification

Normative rules:
- Addresses physical KV blocks exclusively via `seq.block_table[logical_idx]`.
- Uses a dedicated device copy Stream + device Event so D2H/H2D overlaps compute.
- Under Q10 default (`persist_state=False`), `capture_state` returns `b""` and `restore_state` is a no-op;
  SWA State is reconstructed by DeepInfer's native zero-state bounded replay (`seq.swa_valid_start = R_q10`).
- Bounded `HostBuffer` pool tracks `leaked_buffers` strictly.
"""

from __future__ import annotations

import threading
import uuid
from typing import Any, Optional, Sequence

from ucm.integration.deepinfer.spi import EventHandle, HostBuffer
from ucm.integration.deepinfer.ucm_cache_adapter import CacheAdapter


def is_real_cache_engine(cache_engine: Any) -> bool:
    """Return True if `cache_engine` exposes a real `[num_gpu_blocks, bytes_per_block]` `gpu_blocks` buffer."""
    return cache_engine is not None and getattr(cache_engine, "gpu_blocks", None) is not None


class _DeviceEventBridge:
    """Thin wrapper unifying `torch.npu.Event`, `torch.cuda.Event`, and CPU no-op events."""

    def __init__(self, device_type: str, torch_mod: Any) -> None:
        self.device_type = device_type
        self._torch = torch_mod
        self._dev_event: Any = None
        if torch_mod is not None:
            if device_type == "npu" and hasattr(torch_mod, "npu"):
                self._dev_event = torch_mod.npu.Event(blocking=False)
            elif device_type == "cuda" and hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                self._dev_event = torch_mod.cuda.Event(blocking=False)

    def record(self, stream: Any) -> None:
        if self._dev_event is not None:
            if stream is not None:
                self._dev_event.record(stream)
            else:
                self._dev_event.record()

    def synchronize(self) -> None:
        if self._dev_event is not None:
            self._dev_event.synchronize()

    def query(self) -> bool:
        if self._dev_event is None:
            return True
        return bool(self._dev_event.query())


class NPUCacheAdapter(CacheAdapter):
    """Phase 2 device `CacheAdapter` for DeepInfer's real `CacheEngine.gpu_blocks`."""

    def __init__(
        self,
        cache_engine: Any,
        cache_config: Any,
        *,
        persist_state: bool = False,
        max_pool_bytes: int = 1024 * 1024 * 1024,
        record_trace: bool = False,
    ) -> None:
        self.cache_engine = cache_engine
        self.cache_config = cache_config
        self.persist_state = bool(persist_state)
        self.max_pool_bytes = max(1024, int(max_pool_bytes))
        self.record_trace = bool(record_trace)

        self._gpu_blocks = getattr(cache_engine, "gpu_blocks", None)
        if self._gpu_blocks is None:
            raise ValueError("NPUCacheAdapter requires cache_engine.gpu_blocks to be initialized")

        # Detect optional torch & device backend
        self._torch: Any = None
        self._device_type: str = "cpu"
        self._copy_stream: Any = None
        self._is_torch_tensor: bool = False
        try:
            import torch  # type: ignore[import-not-found]

            if isinstance(self._gpu_blocks, torch.Tensor):
                self._torch = torch
                self._is_torch_tensor = True
                self._device_type = str(self._gpu_blocks.device.type)
                if self._device_type == "npu" and hasattr(torch, "npu"):
                    self._copy_stream = torch.npu.Stream(device=self._gpu_blocks.device)
                elif self._device_type == "cuda" and torch.cuda.is_available():
                    self._copy_stream = torch.cuda.Stream(device=self._gpu_blocks.device)
        except ImportError:
            pass

        self._lock = threading.RLock()
        self._allocated: dict[str, HostBuffer] = {}
        self._allocated_bytes: int = 0
        self._event_bridges: dict[str, _DeviceEventBridge] = {}
        self.call_trace: list[tuple[str, dict[str, Any]]] = []

    def _trace(self, op: str, **info: Any) -> None:
        if self.record_trace:
            with self._lock:
                self.call_trace.append((op, info))

    @property
    def device_type(self) -> str:
        return self._device_type

    @property
    def num_gpu_blocks(self) -> int:
        if hasattr(self._gpu_blocks, "shape"):
            return int(self._gpu_blocks.shape[0])
        return len(self._gpu_blocks)

    @property
    def bytes_per_block(self) -> int:
        val = getattr(self.cache_config, "bytes_per_block", None)
        if val is not None and int(val) > 0:
            return int(val)
        if hasattr(self._gpu_blocks, "shape") and len(self._gpu_blocks.shape) >= 2:
            return int(self._gpu_blocks.shape[-1])
        if len(self._gpu_blocks) > 0:
            return len(self._gpu_blocks[0])
        raise ValueError("Cannot determine bytes_per_block from cache_config or gpu_blocks")

    @property
    def state_bytes(self) -> int:
        if not self.persist_state:
            return 0
        val = getattr(self.cache_engine, "state_size_to_disk", None)
        if val is not None:
            return int(val)
        return int(getattr(self.cache_config, "bytes_of_state_per_seqs", 0) or 0)

    def _resolve_phys_ids(self, seq: Any, block_indices: Sequence[int]) -> list[int]:
        block_table = getattr(seq, "block_table", None)
        if block_table is None:
            raise ValueError(
                f"Sequence {getattr(seq, 'request_id', '?')!r} does not expose block_table "
                "(requires Phase 2 pybind_sequence.cpp readonly block_table binding)."
            )
        bt_len = len(block_table)
        max_blocks = self.num_gpu_blocks
        phys_ids: list[int] = []
        for lidx in block_indices:
            idx = int(lidx)
            if idx < 0 or idx >= bt_len:
                raise IndexError(f"Logical block index {idx} out of range for block_table len={bt_len}")
            pid = int(block_table[idx])
            if pid < 0 or pid >= max_blocks:
                raise IndexError(f"Physical block id {pid} out of range [0, {max_blocks})")
            phys_ids.append(pid)
        return phys_ids

    def _stream_ctx(self) -> Any:
        if self._torch is None or self._copy_stream is None:
            import contextlib

            return contextlib.nullcontext()
        if self._device_type == "npu" and hasattr(self._torch, "npu"):
            return self._torch.npu.stream(self._copy_stream)
        if self._device_type == "cuda":
            return self._torch.cuda.stream(self._copy_stream)
        import contextlib

        return contextlib.nullcontext()

    def _wait_compute_stream_on_copy(self) -> None:
        """Ensure copy stream waits for current compute stream before reading newly written KV blocks."""
        if self._torch is None or self._copy_stream is None:
            return
        if self._device_type == "npu" and hasattr(self._torch, "npu"):
            self._copy_stream.wait_stream(self._torch.npu.current_stream(self._gpu_blocks.device))
        elif self._device_type == "cuda":
            self._copy_stream.wait_stream(self._torch.cuda.current_stream(self._gpu_blocks.device))

    def capture_blocks(self, seq: Any, block_indices: Sequence[int]) -> bytes:
        sorted_indices = sorted(int(i) for i in block_indices)
        self._trace("capture_blocks", request_id=getattr(seq, "request_id", ""), block_indices=sorted_indices)
        if not sorted_indices:
            return b""

        phys_ids = self._resolve_phys_ids(seq, sorted_indices)
        bsize = self.bytes_per_block

        if self._is_torch_tensor and self._torch is not None:
            torch = self._torch
            self._wait_compute_stream_on_copy()
            pin = self._device_type in ("npu", "cuda")
            host_tensor = torch.empty((len(phys_ids), bsize), dtype=torch.uint8, device="cpu", pin_memory=pin)
            with self._stream_ctx():
                for pos, pid in enumerate(phys_ids):
                    host_tensor[pos].copy_(self._gpu_blocks[pid, :bsize], non_blocking=pin)
            if self._copy_stream is not None:
                self._copy_stream.synchronize()
            return bytes(host_tensor.numpy().tobytes())

        # Duck-typed numpy / list[bytearray] fallback for CPU testing without torch
        out = bytearray(len(phys_ids) * bsize)
        for pos, pid in enumerate(phys_ids):
            row = self._gpu_blocks[pid]
            raw = row.tobytes() if hasattr(row, "tobytes") else bytes(row)
            if len(raw) < bsize:
                raise ValueError(f"Physical block {pid} has {len(raw)} bytes < expected {bsize}")
            out[pos * bsize : (pos + 1) * bsize] = raw[:bsize]
        return bytes(out)

    def restore_blocks(self, seq: Any, block_indices: Sequence[int], data: bytes) -> None:
        sorted_indices = sorted(int(i) for i in block_indices)
        self._trace("restore_blocks", request_id=getattr(seq, "request_id", ""), block_indices=sorted_indices, size=len(data))
        if not sorted_indices:
            return

        bsize = self.bytes_per_block
        expected = len(sorted_indices) * bsize
        if len(data) != expected:
            raise ValueError(f"restore_blocks size mismatch: got {len(data)}, expected {expected}")

        phys_ids = self._resolve_phys_ids(seq, sorted_indices)

        if self._is_torch_tensor and self._torch is not None:
            torch = self._torch
            pin = self._device_type in ("npu", "cuda")
            src_cpu = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(len(phys_ids), bsize)
            if pin:
                src_cpu = src_cpu.pin_memory()
            with self._stream_ctx():
                for pos, pid in enumerate(phys_ids):
                    self._gpu_blocks[pid, :bsize].copy_(src_cpu[pos], non_blocking=pin)
            if self._copy_stream is not None:
                self._copy_stream.synchronize()
            return

        # Duck-typed numpy / list[bytearray] fallback
        for pos, pid in enumerate(phys_ids):
            chunk = data[pos * bsize : (pos + 1) * bsize]
            row = self._gpu_blocks[pid]
            if hasattr(row, "dtype") and hasattr(row, "__setitem__"):
                import numpy as np  # type: ignore[import-not-found]

                row[:bsize] = np.frombuffer(chunk, dtype=np.uint8)
            else:
                row[:bsize] = chunk

    def capture_state(self, seq: Any, boundary: int) -> bytes:
        self._trace("capture_state", request_id=getattr(seq, "request_id", ""), boundary=int(boundary))
        if not self.persist_state:
            # Phase 2 Q10 default: SWA State is NOT persisted; reconstructed via swa_valid_start replay
            return b""
        gpu_cache = getattr(self.cache_engine, "gpu_cache", None)
        gpu_states = getattr(self.cache_engine, "gpu_states", None)
        state_id = int(getattr(seq, "state_id", -1))
        if gpu_cache is None or gpu_states is None or state_id < 0:
            return b""
        st_tensor = gpu_cache.select_state_slice_to_store(state_id, int(boundary), gpu_states)
        if st_tensor is None:
            return b""
        return bytes(st_tensor.detach().cpu().contiguous().numpy().tobytes())

    def restore_state(self, seq: Any, boundary: int, data: bytes) -> None:
        self._trace("restore_state", request_id=getattr(seq, "request_id", ""), boundary=int(boundary), size=len(data))
        if not self.persist_state or not data:
            return
        gpu_cache = getattr(self.cache_engine, "gpu_cache", None)
        gpu_states = getattr(self.cache_engine, "gpu_states", None)
        state_id = int(getattr(seq, "state_id", -1))
        if gpu_cache is None or gpu_states is None or state_id < 0 or self._torch is None:
            return
        st_tensor = self._torch.frombuffer(bytearray(data), dtype=self._torch.uint8).to(gpu_states.device)
        gpu_cache.load_state_from_store_to_prefill_cache(state_id, int(boundary), st_tensor, gpu_states)

    def new_event(self) -> EventHandle:
        ev = EventHandle(event_id=f"npu-ev-{uuid.uuid4().hex[:12]}")
        bridge = _DeviceEventBridge(self._device_type, self._torch)
        with self._lock:
            self._event_bridges[ev.event_id] = bridge
        self._trace("new_event", event_id=ev.event_id)
        return ev

    def record_event(self, event: EventHandle) -> None:
        self._trace("record_event", event_id=event.event_id)
        event.mark_recorded()
        with self._lock:
            bridge = self._event_bridges.get(event.event_id)
        if bridge is not None:
            bridge.record(self._copy_stream)
        if self._device_type == "cpu":
            event.mark_complete()

    def wait_event(self, event: EventHandle, timeout: Optional[float] = None) -> bool:
        self._trace("wait_event", event_id=event.event_id, timeout=timeout)
        with self._lock:
            bridge = self._event_bridges.pop(event.event_id, None)
        if bridge is not None:
            try:
                bridge.synchronize()
                event.mark_complete()
                return True
            except BaseException as exc:
                event.mark_complete(error=exc)
                return True
        return event.wait(timeout=timeout)

    def allocate_host_buffer(self, size: int) -> HostBuffer:
        req_size = max(0, int(size))
        with self._lock:
            if self._allocated_bytes + req_size > self.max_pool_bytes:
                raise MemoryError(
                    f"NPUCacheAdapter host buffer pool exhausted: used={self._allocated_bytes}, req={req_size}, max={self.max_pool_bytes}"
                )
            buf = HostBuffer(buffer_id=f"npu-buf-{uuid.uuid4().hex[:12]}", size=req_size, data=bytearray(req_size))
            self._allocated[buf.buffer_id] = buf
            self._allocated_bytes += req_size
        self._trace("allocate_host_buffer", buffer_id=buf.buffer_id, size=req_size)
        return buf

    def release_host_buffer(self, buffer: HostBuffer) -> None:
        with self._lock:
            if buffer.released:
                return
            buffer.released = True
            self._allocated.pop(buffer.buffer_id, None)
            self._allocated_bytes = max(0, self._allocated_bytes - buffer.size)
        self._trace("release_host_buffer", buffer_id=buffer.buffer_id, size=buffer.size)

    def cancel_pending(self) -> int:
        with self._lock:
            count = len(self._event_bridges)
            self._event_bridges.clear()
        self._trace("cancel_pending", cancelled=count)
        return count

    @property
    def leaked_buffers(self) -> int:
        with self._lock:
            return len(self._allocated)
