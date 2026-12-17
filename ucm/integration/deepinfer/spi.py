"""SPI v1.0 contract for UCM <-> DeepInfer external KV cache integration.

Normative reference: PRD_UCM_DeepInfer_Adaptation_v1.3.md Appendix A & B.1.
Must remain strictly identical in constants, error codes, dataclass fields,
and 13 method signatures to DeepInfer's `deepinfer/serving/spi.py`.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

SPI_VERSION: str = "1.0"
KV_FORMAT_VERSION: str = "UCM-DI-KV-v1"
DEFAULT_ENGINE_VERSION: str = "cdd32f0"
INDEX_SCHEMA_VERSION: str = "ucm-di-index-v1"
SNAPSHOT_SCHEMA_VERSION: str = "ucm-di-snapshot-v1"

# Appendix A.6 Error Codes (canonical registry)
ERR_SPI_VERSION_MISMATCH = "SPI_VERSION_MISMATCH"
ERR_UNKNOWN_CONFIG_KEY = "UNKNOWN_CONFIG_KEY"
ERR_INVALID_CONFIG = "INVALID_CONFIG"
ERR_LAYOUT_MISMATCH = "LAYOUT_MISMATCH"
ERR_WEIGHTS_MANIFEST_MISMATCH = "WEIGHTS_MANIFEST_MISMATCH"
ERR_ALLOW_PLAINTEXT_BLOCKED = "ALLOW_PLAINTEXT_BLOCKED"
ERR_CHECKSUM_ALGO_UNSUPPORTED = "CHECKSUM_ALGO_UNSUPPORTED"
ERR_TENANT_REQUIRED = "TENANT_REQUIRED"
ERR_TENANT_MISMATCH = "TENANT_MISMATCH"
ERR_NAMESPACE_MISMATCH = "NAMESPACE_MISMATCH"
ERR_CHECKSUM_MISMATCH = "CHECKSUM_MISMATCH"
ERR_STORAGE_UNAVAILABLE = "STORAGE_UNAVAILABLE"
ERR_INDEX_CONFLICT = "INDEX_CONFLICT"
ERR_HANDOFF_NOT_ENABLED = "HANDOFF_NOT_ENABLED"
ERR_HANDOFF_QUEUE_FULL = "HANDOFF_QUEUE_FULL"
ERR_PREFIX_MISSING_OR_CORRUPT = "PREFIX_MISSING_OR_CORRUPT"
ERR_HANDOFF_NACK = "HANDOFF_NACK"
ERR_HANDOFF_ABORT = "HANDOFF_ABORT"
ERR_BAD_HANDOFF_META = "BAD_HANDOFF_META"
ERR_MULTI_NODE_GC_NO_COORDINATOR = "MULTI_NODE_GC_NO_COORDINATOR"
ERR_INVALID_STATE = "INVALID_STATE"

ERROR_CODES: frozenset[str] = frozenset(
    {
        ERR_SPI_VERSION_MISMATCH,
        ERR_UNKNOWN_CONFIG_KEY,
        ERR_INVALID_CONFIG,
        ERR_LAYOUT_MISMATCH,
        ERR_WEIGHTS_MANIFEST_MISMATCH,
        ERR_ALLOW_PLAINTEXT_BLOCKED,
        ERR_CHECKSUM_ALGO_UNSUPPORTED,
        ERR_TENANT_REQUIRED,
        ERR_TENANT_MISMATCH,
        ERR_NAMESPACE_MISMATCH,
        ERR_CHECKSUM_MISMATCH,
        ERR_STORAGE_UNAVAILABLE,
        ERR_INDEX_CONFLICT,
        ERR_HANDOFF_NOT_ENABLED,
        ERR_HANDOFF_QUEUE_FULL,
        ERR_PREFIX_MISSING_OR_CORRUPT,
        ERR_HANDOFF_NACK,
        ERR_HANDOFF_ABORT,
        ERR_BAD_HANDOFF_META,
        ERR_MULTI_NODE_GC_NO_COORDINATOR,
        ERR_INVALID_STATE,
    }
)

SPI_METHODS: tuple[str, ...] = (
    "initialize",
    "prepare",
    "before_prefill",
    "stage_prefill",
    "after_prefill",
    "stage_decode",
    "after_decode",
    "export_handoff",
    "import_handoff",
    "cancel",
    "finish",
    "stats",
    "close",
)


class SpiError(Exception):
    """Structured SPI v1.0 error with fail-closed and retryability metadata."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        fail_closed: bool = True,
    ) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.retryable = retryable
        self.fail_closed = fail_closed


@dataclass
class RequestContext:
    """Per-request authenticated context propagated from DeepInfer to UCM."""

    request_id: str
    tenant_id: str = ""
    media_digest: str = ""
    traceparent: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PrepareResult:
    """Appendix A.3 return value of `connector.prepare(...)`."""

    request_id: str
    kv_matched_tokens: int
    matched_blocks: int
    block_keys: list[str]
    restorable_tokens: int
    resumed_tokens: int
    block_keys_for_resume: list[str]
    state_restored: bool
    state_restored_tokens: int
    loaded_kv_bytes: int
    loaded_state_bytes: int
    load_latency_s: float
    degraded: bool
    detail: str = ""


@dataclass
class PublishResult:
    """Appendix A.3 return value of storage publish operations."""

    status: str  # "ok" | "conflict" | "error"
    key: str
    code: Optional[str] = None


@dataclass
class ImportResult:
    """Appendix A.3 / Phase 3 return value of `import_handoff(...)`."""

    ack: bool
    code: Optional[str] = None
    message: Optional[str] = None
    state_handle: Optional[str] = None
    request_id: Optional[str] = None


@dataclass
class HandoffRequest:
    """Phase 3 P/D handoff export request descriptor (placeholder in Phase 1)."""

    handoff_id: str
    attempt_id: int
    request_id: str
    handoff_mode: str  # "zero_hop" | "recompute_tail"
    tenant_id: str
    media_digest: str = ""
    seq_seed: Optional[int] = None
    sample_position: Optional[int] = None
    mtp_tag: int = 0


@dataclass
class HandoffArtifact:
    """Phase 3 P/D handoff export artifact descriptor (placeholder in Phase 1)."""

    handoff_id: str
    attempt_id: int
    request_id: str
    namespace: str
    tenant_id: str
    restorable_tokens: int
    aligned_block_keys: list[str] = field(default_factory=list)
    partial_tail_handle: Optional[str] = None
    state_handle: Optional[str] = None
    publish_fence_token: Optional[str] = None
    pin_lease_id: Optional[str] = None


@dataclass
class EventHandle:
    """Synchronization handle representing an async D2H/H2D copy event."""

    event_id: str
    _event: threading.Event = field(default_factory=threading.Event, repr=False)
    recorded: bool = False
    error: Optional[BaseException] = None

    def mark_recorded(self) -> None:
        self.recorded = True

    def mark_complete(self, error: Optional[BaseException] = None) -> None:
        self.error = error
        self._event.set()

    def done(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._event.wait(timeout=timeout)


@dataclass
class HostBuffer:
    """Bounded host memory buffer handle allocated via `CacheAdapter`."""

    buffer_id: str
    size: int
    data: bytearray = field(default_factory=bytearray, repr=False)
    released: bool = False


class WaitHandle:
    """Appendix A.5 cancellation / async completion wait handle.

    `wait(timeout)` returns True if completed before timeout, False otherwise (never raises).
    """

    def __init__(self, *, done: bool = False, result: Any = None, error: Optional[BaseException] = None) -> None:
        self._event = threading.Event()
        self.result: Any = result
        self.error: Optional[BaseException] = error
        if done:
            self._event.set()

    def set_complete(self, result: Any = None, error: Optional[BaseException] = None) -> None:
        self.result = result
        self.error = error
        self._event.set()

    def done(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._event.wait(timeout=timeout)


class DeepInferKVConnector(ABC):
    """SPI v1.0 abstract interface (1 version attribute + 13 methods)."""

    spi_version: str = SPI_VERSION

    @abstractmethod
    def initialize(self, cache_engine: Any, cache_config: Any) -> None:
        ...

    @abstractmethod
    def prepare(self, seq: Any, scheduler: Any, *, context: RequestContext) -> PrepareResult:
        ...

    @abstractmethod
    def before_prefill(self, seq: Any, query_len: int, end: int) -> None:
        ...

    @abstractmethod
    def stage_prefill(self, seq: Any, end: int) -> None:
        ...

    @abstractmethod
    def after_prefill(self, seq: Any, query_len: int, end: int) -> None:
        ...

    @abstractmethod
    def stage_decode(self, seq: Any, end: int) -> None:
        ...

    @abstractmethod
    def after_decode(self, seq: Any) -> None:
        ...

    @abstractmethod
    def export_handoff(self, seq: Any, handoff_req: HandoffRequest) -> HandoffArtifact:
        ...

    @abstractmethod
    def import_handoff(self, seq: Any, scheduler: Any, handoff_meta: Any) -> ImportResult:
        ...

    @abstractmethod
    def cancel(self, request_id: str) -> WaitHandle:
        ...

    @abstractmethod
    def finish(self, request_id: str, *, wait_writes: bool = False) -> dict[str, Any]:
        ...

    @abstractmethod
    def stats(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def close(self) -> None:
        ...
