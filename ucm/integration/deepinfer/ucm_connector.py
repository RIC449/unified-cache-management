"""SPI v1.0 DeepInferConnector implementation (FR-04 / Appendix A-D / U-P1-08..11)."""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from ucm.integration.deepinfer.spi import (
    DEFAULT_ENGINE_VERSION,
    ERR_HANDOFF_NOT_ENABLED,
    ERR_INVALID_STATE,
    ERR_LAYOUT_MISMATCH,
    ERR_STORAGE_UNAVAILABLE,
    ERR_TENANT_REQUIRED,
    ERR_WEIGHTS_MANIFEST_MISMATCH,
    KV_FORMAT_VERSION,
    SPI_VERSION,
    DeepInferKVConnector,
    EventHandle,
    HandoffArtifact,
    HandoffRequest,
    HostBuffer,
    ImportResult,
    PrepareResult,
    RequestContext,
    SpiError,
    WaitHandle,
)
from ucm.integration.deepinfer.ucm_block_hasher import (
    MOCK_FIXTURE_WEIGHTS_DIGEST,
    compute_decode_persist_boundary,
    compute_namespace,
    compute_prefix_chain,
    derive_keep_tokens,
    plan_snapshots,
    verify_and_compute_weights_digest,
)
from ucm.integration.deepinfer.ucm_cache_adapter import CacheAdapter, MockCacheAdapter
from ucm.integration.deepinfer.ucm_npu_cache_adapter import NPUCacheAdapter, is_real_cache_engine
from ucm.integration.deepinfer.ucm_config import (
    UcmDeepInferConfig,
    load_model_config_window_size,
    resolve_model_paths,
    validate_runtime_gates,
    validate_ucm_config,
)
from ucm.integration.deepinfer.ucm_io import OptIO
from ucm.integration.deepinfer.ucm_metrics import MetricsCollector
from ucm.integration.deepinfer.ucm_recovery import recover_store
from ucm.integration.deepinfer.ucm_store import (
    PosixBlockStore,
    PrefixBackend,
    TieredBackend,
    root_parent_chain_hash,
)

# Per-request lifecycle states (Appendix A.5)
STATE_INIT = "INIT"
STATE_PREPARED = "PREPARED"
STATE_PREFILLING = "PREFILLING"
STATE_DECODING = "DECODING"
STATE_FINISHING = "FINISHING"
STATE_FINISHED = "FINISHED"
STATE_CANCELLING = "CANCELLING"
STATE_CANCELLED = "CANCELLED"
TERMINAL_STATES = frozenset({STATE_FINISHED, STATE_CANCELLED})


@dataclass
class _StagedSnapshot:
    boundary: int
    start_block_idx: int
    end_block_idx: int  # exclusive
    kv_buffer: HostBuffer
    state_buffer: HostBuffer
    event: EventHandle
    token_ids_snapshot: list[int]
    is_decode: bool = False


@dataclass
class _RequestState:
    request_id: str
    tenant_id: str
    media_digest: str
    namespace: str
    prompt_len: int
    usable_query_tokens: int
    prefix_chain: list[tuple[str, str]]  # (key_i, prefix_hash_i)
    saved_chunk_checkpoints: list[int]
    state: str = STATE_INIT
    created_at: float = field(default_factory=time.monotonic)
    prepare_result: Optional[PrepareResult] = None
    last_persisted_boundary: int = 0
    last_staged_boundary: int = 0
    chunk_temp_buffer: Optional[dict[str, Any]] = None
    staged_prefill_snapshots: list[_StagedSnapshot] = field(default_factory=list)
    staged_decode_snapshot: Optional[_StagedSnapshot] = None
    pinned_keys: set[str] = field(default_factory=set)
    persisted_blocks: set[int] = field(default_factory=set)
    # Per-request counters (Appendix A.7)
    kv_matched_tokens: int = 0
    matched_blocks: int = 0
    restorable_tokens: int = 0
    resumed_tokens: int = 0
    saved_tokens: int = 0
    store_read_bytes: int = 0
    store_write_bytes: int = 0
    state_read_bytes: int = 0
    state_write_bytes: int = 0
    state_restored: bool = False
    state_restored_tokens: int = 0
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    decode_checkpoints: int = 0
    dropped_writes: int = 0
    load_timeouts: int = 0
    checksum_errors: int = 0
    state_checksum_errors: int = 0
    cancelled: bool = False
    finish_stats: Optional[dict[str, Any]] = None
    cancel_handle: Optional[WaitHandle] = None


def _extract_prompt_tokens(seq: Any) -> list[int]:
    if hasattr(seq, "prompt_token_ids"):
        return [int(t) for t in seq.prompt_token_ids]
    if hasattr(seq, "data") and hasattr(seq.data, "get_token_ids"):
        plen = seq.get_prompt_len() if hasattr(seq, "get_prompt_len") else seq.get_len()
        return [int(t) for t in seq.data.get_token_ids()[:plen]]
    raise SpiError(ERR_INVALID_STATE, "Sequence object provides neither prompt_token_ids nor data.get_token_ids()")


def _extract_all_tokens(seq: Any) -> list[int]:
    if hasattr(seq, "get_token_ids"):
        return [int(t) for t in seq.get_token_ids()]
    if hasattr(seq, "data") and hasattr(seq.data, "get_token_ids"):
        return [int(t) for t in seq.data.get_token_ids()]
    if hasattr(seq, "token_ids"):
        return [int(t) for t in seq.token_ids]
    return _extract_prompt_tokens(seq)


class DeepInferConnector(DeepInferKVConnector):
    """Phase 1 Normal-mode UCM KV prefix cache connector for DeepInfer (SPI v1.0)."""

    spi_version: str = SPI_VERSION

    def __init__(
        self,
        config: UcmDeepInferConfig | Mapping[str, Any] | None = None,
        *,
        required: bool = False,
        backend: Optional[PrefixBackend] = None,
        dma_delay_s: float = 0.0,
        write_delay_s: float = 0.0,
        read_delay_s: float = 0.0,
        engine_version: str = DEFAULT_ENGINE_VERSION,
        kv_format_version: str = KV_FORMAT_VERSION,
        q10_mode: Optional[bool] = None,
    ) -> None:
        if config is None:
            self.config = UcmDeepInferConfig()
        elif isinstance(config, UcmDeepInferConfig):
            self.config = config
        else:
            self.config = validate_ucm_config(config, runtime_check=False)

        self.required = bool(required)
        self._injected_backend = backend
        self._dma_delay_s = dma_delay_s
        self._write_delay_s = write_delay_s
        self._read_delay_s = read_delay_s
        self.engine_version = engine_version
        self.kv_format_version = kv_format_version
        self._q10_mode_override: Optional[bool] = q10_mode
        self._q10_mode: bool = bool(q10_mode) if q10_mode is not None else False
        self._lookahead_tokens: int = 0

        self._lock = threading.RLock()
        self._initialized = False
        self._closed = False
        self._prefix_cache_enabled = False
        self._effective_keep_tokens: int = self.config.keep_tokens
        self._weights_digest: str = MOCK_FIXTURE_WEIGHTS_DIGEST
        self._backend: Optional[PrefixBackend] = None
        self._posix_l2: Optional[PosixBlockStore] = None
        self._cache_adapter: Optional[CacheAdapter] = None
        self._optio: Optional[OptIO] = None
        self._metrics = MetricsCollector()
        self._requests: dict[str, _RequestState] = {}
        self._finished_stats_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._max_finished_cache: int = 4096
        self._pin_refcounts: dict[tuple[str, str], int] = {}
        self.recovery_reports: list[Any] = []
        self.call_trace: list[tuple[str, dict[str, Any]]] = []

    def _trace(self, method: str, **kwargs: Any) -> None:
        if self.config.enable_record_traces:
            with self._lock:
                self.call_trace.append((method, kwargs))

    @property
    def cache_adapter(self) -> Optional[CacheAdapter]:
        return self._cache_adapter

    @property
    def backend(self) -> Optional[PrefixBackend]:
        return self._backend

    @property
    def optio(self) -> Optional[OptIO]:
        return self._optio

    @property
    def weights_digest(self) -> str:
        return self._weights_digest

    @property
    def effective_keep_tokens(self) -> int:
        return self._effective_keep_tokens

    @property
    def prefix_cache_enabled(self) -> bool:
        return self._prefix_cache_enabled

    @property
    def q10_mode(self) -> bool:
        return self._q10_mode

    def initialize(self, cache_engine: Any, cache_config: Any) -> None:
        self._trace("initialize")
        with self._lock:
            if self._closed:
                raise SpiError(ERR_INVALID_STATE, "Connector already closed", fail_closed=True)
            if self._initialized:
                raise SpiError(ERR_INVALID_STATE, "Connector already initialized", fail_closed=True)

            # 1. Runtime Fail-Closed config/security/checksum gates
            validate_runtime_gates(self.config)

            # 2. Validate cache_config layout (block_size=128, cp_size=1)
            cfg_block_size = int(getattr(cache_config, "block_size", self.config.block_size))
            cfg_cp_size = int(getattr(cache_config, "cp_size", self.config.cp_size))
            if cfg_block_size != 128 or cfg_cp_size != 1:
                raise SpiError(
                    ERR_LAYOUT_MISMATCH,
                    f"cache_config layout mismatch: block_size={cfg_block_size}, cp_size={cfg_cp_size} (expected 128, 1)",
                    fail_closed=True,
                )

            # Engine version & lookahead_tokens override if provided by cache_config / config view
            eng_ver = getattr(cache_config, "engine_version", None)
            if isinstance(eng_ver, str) and eng_ver.strip():
                self.engine_version = eng_ver.strip()
            self._lookahead_tokens = max(0, int(getattr(cache_config, "lookahead_tokens", 0) or 0))

            # 3. Resolve model paths cleanly (no double-joining) & optional model_config_path
            model_root, manifest_path, model_config_path = resolve_model_paths(self.config)
            ws_from_mcfg = load_model_config_window_size(model_config_path)

            # 4. Derive / validate YoCo keep_tokens (honor cache_config, model_config, and env fallback)
            window_size = int(ws_from_mcfg if ws_from_mcfg is not None else getattr(cache_config, "window_size", 128))
            env_bt_raw = os.environ.get("DEEPINFER_MAX_BACKTRACKING_TOKENS", "0")
            try:
                env_bt = max(0, int(env_bt_raw))
            except ValueError:
                env_bt = 0
            max_bt = max(int(getattr(cache_config, "max_backtracking_tokens", 0)), env_bt)
            use_nextn = int(getattr(cache_config, "use_nextn_decode", 5))
            max_nextn = int(getattr(cache_config, "max_nextn", 5))
            explicit_keep = self.config.keep_tokens if (self.config.yoco == "off" or self.config.keep_tokens > 0) else None
            self._effective_keep_tokens = derive_keep_tokens(
                self.config.yoco,
                explicit_keep_tokens=explicit_keep,
                window_size=window_size,
                max_backtracking_tokens=max_bt,
                use_nextn_decode=use_nextn,
                max_nextn=max_nextn,
                keep_tokens_conservative=self.config.keep_tokens_conservative,
            )

            # 5. Verify weights_digest (Fail-Closed on mismatch)
            if model_root is not None:
                cache_file = (Path(self.config.root) / ".weights_digest_cache.json") if self.config.weights_digest_cache else None
                self._weights_digest, _ = verify_and_compute_weights_digest(
                    model_root,
                    manifest_path=manifest_path,
                    weights_digest_cache=self.config.weights_digest_cache,
                    cache_file=cache_file,
                    require_core=True,
                )
            elif self.config.profile == "local-mock" and manifest_path is None:
                self._weights_digest = MOCK_FIXTURE_WEIGHTS_DIGEST
            else:
                raise SpiError(
                    ERR_WEIGHTS_MANIFEST_MISMATCH,
                    f"Cannot resolve model_root for profile={self.config.profile!r}; Fail-Closed.",
                    fail_closed=True,
                )

            # 6. Construct CacheAdapter & determine Phase 1 Mock vs Phase 2 Q10 mode
            real_engine = is_real_cache_engine(cache_engine)
            self._q10_mode = self._q10_mode_override if self._q10_mode_override is not None else real_engine
            if real_engine:
                self._cache_adapter = NPUCacheAdapter(
                    cache_engine,
                    cache_config,
                    persist_state=not self._q10_mode,
                    record_trace=self.config.enable_record_traces,
                )
            else:
                self._cache_adapter = MockCacheAdapter(
                    cache_engine,
                    cache_config,
                    dma_delay_s=self._dma_delay_s,
                    record_trace=self.config.enable_record_traces,
                )

            # 6. Initialize storage backend + startup recovery (degrade only if required=False and storage unavailable)
            try:
                if self._injected_backend is not None:
                    self._backend = self._injected_backend
                    if isinstance(self._injected_backend, TieredBackend):
                        self._posix_l2 = self._injected_backend.l2
                    elif isinstance(self._injected_backend, PosixBlockStore):
                        self._posix_l2 = self._injected_backend
                else:
                    l2 = PosixBlockStore(
                        self.config.root,
                        checksum_algo=self.config.block_checksum_algo,
                        allow_plaintext=self.config.allow_plaintext,
                        write_delay_s=self._write_delay_s,
                        read_delay_s=self._read_delay_s,
                    )
                    self._posix_l2 = l2
                    if self.config.backend_type == "tiered":
                        l1_cap = int(self.config.cache_buffer_capacity_gb) * (1024**3)
                        self._backend = TieredBackend(l2=l2, l1_capacity_bytes=l1_cap)
                    else:
                        self._backend = l2

                if self._posix_l2 is not None:
                    reports = recover_store(
                        self._posix_l2,
                        orphan_tmp_ttl_s=float(self.config.orphan_tmp_ttl_s),
                        verify_blob_checksums=(self.config.block_checksum_algo != "none"),
                    )
                    self.recovery_reports = reports
                    total_orphans = sum(r.total_recovered_orphans for r in reports)
                    if total_orphans > 0:
                        self._metrics.inc("recovered_orphans", total_orphans)

                self._optio = OptIO(
                    self._cache_adapter,
                    async_store=self.config.async_store,
                    max_pending=self.config.max_pending,
                    timeout_ms=self.config.timeout_ms,
                    backpressure_policy=self.config.backpressure_policy,
                )
                self._prefix_cache_enabled = True
            except SpiError as exc:
                if exc.code == ERR_STORAGE_UNAVAILABLE and not self.required:
                    self._backend = None
                    self._posix_l2 = None
                    self._optio = None
                    self._prefix_cache_enabled = False
                else:
                    raise

            # 7. Bind dynamic gauges
            self._metrics.bind_gauge("pending_writes", lambda: self._optio.pending_writes if self._optio else 0)
            self._metrics.bind_gauge("quarantined_tasks", lambda: self._optio.quarantined_tasks if self._optio else 0)
            self._metrics.bind_gauge("leaked_buffers", lambda: self._cache_adapter.leaked_buffers if self._cache_adapter else 0)
            self._metrics.bind_gauge("store_used_bytes", lambda: self._backend.used_bytes() if self._backend else 0)
            self._metrics.bind_gauge("prefix_cache_enabled", lambda: 1 if self._prefix_cache_enabled else 0)
            self._initialized = True

    def _require_ready(self) -> None:
        if not self._initialized or self._closed:
            raise SpiError(ERR_INVALID_STATE, "Connector is not initialized or already closed", fail_closed=True)

    def _pin_keys(self, req: _RequestState, keys: list[str]) -> None:
        with self._lock:
            for k in keys:
                if k not in req.pinned_keys:
                    req.pinned_keys.add(k)
                    pk = (req.namespace, k)
                    self._pin_refcounts[pk] = self._pin_refcounts.get(pk, 0) + 1

    def _release_pins(self, req: _RequestState) -> None:
        with self._lock:
            for k in list(req.pinned_keys):
                pk = (req.namespace, k)
                cnt = self._pin_refcounts.get(pk, 0) - 1
                if cnt <= 0:
                    self._pin_refcounts.pop(pk, None)
                else:
                    self._pin_refcounts[pk] = cnt
            req.pinned_keys.clear()

    def _release_single_snapshot(self, snap: _StagedSnapshot) -> None:
        """Wait for snapshot's DMA EventHandle BEFORE releasing its HostBuffers (Appendix A.5)."""
        if self._cache_adapter is None:
            return
        if snap.event is not None and not snap.event.done():
            self._cache_adapter.wait_event(snap.event, timeout=None)
        self._cache_adapter.release_host_buffer(snap.kv_buffer)
        self._cache_adapter.release_host_buffer(snap.state_buffer)

    def _release_staged_buffers(self, req: _RequestState) -> None:
        snaps = list(req.staged_prefill_snapshots)
        req.staged_prefill_snapshots.clear()
        dec_snap = req.staged_decode_snapshot
        req.staged_decode_snapshot = None
        if self._cache_adapter is None:
            return
        for snap in snaps:
            self._release_single_snapshot(snap)
        if dec_snap is not None:
            self._release_single_snapshot(dec_snap)

    def _compute_ns(self, tenant_id: str) -> str:
        return compute_namespace(
            tenant_id=tenant_id,
            weights_digest=self._weights_digest,
            model_id=self.config.model_id,
            revision=self.config.revision,
            dtype=self.config.dtype,
            block_size=self.config.block_size,
            stride=self.config.stride,
            cp_size=self.config.cp_size,
            mtp=self.config.mtp,
            mtp_varlen=self.config.mtp_varlen,
            zos=self.config.zos,
            yoco=self.config.yoco,
            keep_tokens=self._effective_keep_tokens,
            protocol_version=SPI_VERSION,
            kv_format_version=self.kv_format_version,
            engine_version=self.engine_version,
            tenant_isolation=self.config.tenant_isolation,
        )

    def prepare(self, seq: Any, scheduler: Any, *, context: RequestContext) -> PrepareResult:
        self._require_ready()
        t0 = time.monotonic()
        req_id = str(getattr(seq, "request_id", context.request_id))
        self._trace("prepare", request_id=req_id, tenant_id=context.tenant_id)

        with self._lock:
            existing = self._requests.get(req_id)
            if existing is not None:
                if existing.state == STATE_PREPARED and existing.prepare_result is not None:
                    return existing.prepare_result
                raise SpiError(
                    ERR_INVALID_STATE,
                    f"prepare() called for request {req_id!r} in invalid state {existing.state}",
                    fail_closed=False,
                )

        if self.config.tenant_isolation and (not isinstance(context.tenant_id, str) or not context.tenant_id.strip()):
            raise SpiError(ERR_TENANT_REQUIRED, "Non-empty RequestContext.tenant_id is required when tenant_isolation=true", fail_closed=True)

        prompt_tokens = _extract_prompt_tokens(seq)
        prompt_len = len(prompt_tokens)
        stride = self.config.stride
        usable = max(0, prompt_len - self._effective_keep_tokens)
        query_blocks = prompt_len // stride
        # Snapshot chunk_checkpoints during prepare() because DeepInfer C++ scheduler pops them in _schedule_prefill
        saved_cps = list(getattr(seq, "chunk_checkpoints", ()) or ())
        ns = self._compute_ns(context.tenant_id)
        prefix_chain = compute_prefix_chain(
            prompt_tokens,
            namespace=ns,
            tenant_id=context.tenant_id,
            keep_tokens=self._effective_keep_tokens,
            stride=stride,
            media_digest=context.media_digest,
        )

        # Register immediately in STATE_INIT so concurrent cancel()/finish() during slow prepare() is never lost (H2)
        req = _RequestState(
            request_id=req_id,
            tenant_id=context.tenant_id,
            media_digest=context.media_digest,
            namespace=ns,
            prompt_len=prompt_len,
            usable_query_tokens=usable,
            prefix_chain=prefix_chain,
            saved_chunk_checkpoints=saved_cps,
            state=STATE_INIT,
        )
        with self._lock:
            existing = self._requests.get(req_id)
            if existing is not None:
                if existing.state == STATE_PREPARED and existing.prepare_result is not None:
                    return existing.prepare_result
                raise SpiError(
                    ERR_INVALID_STATE,
                    f"prepare() called for request {req_id!r} in invalid state {existing.state}",
                    fail_closed=False,
                )
            # Clear stale idempotency entry on request_id reuse (H3)
            self._finished_stats_cache.pop(req_id, None)
            if self._optio is not None:
                self._optio.clear_request(req_id)
            self._requests[req_id] = req

        # Always account query tokens/blocks (Appendix D)
        self._metrics.inc("query_tokens", prompt_len)
        self._metrics.inc("usable_query_tokens", usable)
        self._metrics.inc("query_blocks", query_blocks)

        def _finalize_prepare(res: Optional[PrepareResult]) -> PrepareResult:
            with self._lock:
                if req.cancelled or res is None:
                    seq.num_cached_tokens = 0
                    self._release_pins(req)
                    req.state = STATE_CANCELLED
                    req.prepare_result = PrepareResult(
                        request_id=req_id,
                        kv_matched_tokens=0,
                        matched_blocks=0,
                        block_keys=[],
                        restorable_tokens=0,
                        resumed_tokens=0,
                        block_keys_for_resume=[],
                        state_restored=False,
                        state_restored_tokens=0,
                        loaded_kv_bytes=0,
                        loaded_state_bytes=0,
                        load_latency_s=time.monotonic() - t0,
                        degraded=True,
                        detail="cancelled_during_prepare",
                    )
                    if req.cancel_handle is not None and not req.cancel_handle.done():
                        req.cancel_handle.set_complete(result={"request_id": req_id, "cancelled": True})
                    return req.prepare_result
                req.state = STATE_PREPARED
                req.prepare_result = res
                return res

        # Degraded no-cache path (required=False and store unavailable)
        if not self._prefix_cache_enabled or self._backend is None or self._cache_adapter is None:
            seq.num_cached_tokens = 0
            return _finalize_prepare(
                PrepareResult(
                    request_id=req_id,
                    kv_matched_tokens=0,
                    matched_blocks=0,
                    block_keys=[],
                    restorable_tokens=0,
                    resumed_tokens=0,
                    block_keys_for_resume=[],
                    state_restored=False,
                    state_restored_tokens=0,
                    loaded_kv_bytes=0,
                    loaded_state_bytes=0,
                    load_latency_s=time.monotonic() - t0,
                    degraded=True,
                    detail="prefix_cache_disabled",
                )
            )

        # No full usable blocks -> miss
        if not prefix_chain:
            seq.num_cached_tokens = 0
            return _finalize_prepare(
                PrepareResult(
                    request_id=req_id,
                    kv_matched_tokens=0,
                    matched_blocks=0,
                    block_keys=[],
                    restorable_tokens=0,
                    resumed_tokens=0,
                    block_keys_for_resume=[],
                    state_restored=False,
                    state_restored_tokens=0,
                    loaded_kv_bytes=0,
                    loaded_state_bytes=0,
                    load_latency_s=time.monotonic() - t0,
                    degraded=False,
                    detail="no_full_blocks",
                )
            )

        # Metadata pre-scan for load_tokens_threshold (before reading/verifying KV blobs; Appendix A.3)
        if self.config.load_tokens_threshold > 0:
            r_candidate = self._estimate_r_candidate(ns, prefix_chain, prompt_len=prompt_len)
            if r_candidate <= self.config.load_tokens_threshold:
                seq.num_cached_tokens = 0
                return _finalize_prepare(
                    PrepareResult(
                        request_id=req_id,
                        kv_matched_tokens=0,
                        matched_blocks=0,
                        block_keys=[],
                        restorable_tokens=0,
                        resumed_tokens=0,
                        block_keys_for_resume=[],
                        state_restored=False,
                        state_restored_tokens=0,
                        loaded_kv_bytes=0,
                        loaded_state_bytes=0,
                        load_latency_s=time.monotonic() - t0,
                        degraded=False,
                        detail="below_load_tokens_threshold",
                    )
                )

        # Read and verify contiguous KV prefix blocks with load timeout & cancellation enforcement
        timeout_s = float(self.config.timeout_ms) / 1000.0
        deadline = t0 + timeout_s
        expected_parent_key = ""
        expected_parent_chain = root_parent_chain_hash(ns)

        matched_entries: list[dict[str, Any]] = []
        matched_kv_bytes: list[bytes] = []
        matched_tiers: list[str] = []
        l2_kv_read_total = 0
        l2_state_read_total = 0
        degraded = False
        detail = "ok"

        for idx, (key, _phash) in enumerate(prefix_chain):
            if req.cancelled:
                return _finalize_prepare(None)
            if time.monotonic() > deadline:
                return self._handle_load_timeout(req, seq, t0, l2_kv_read_total, l2_state_read_total, _finalize_prepare)
            br = self._backend.get_block(namespace=ns, key=key, bypass_l1=self.config.bypass_l1, read_kv=True)
            # Always account actual L2 bytes read, including corrupt or timed-out reads (H10)
            l2_kv_read_total += br.l2_kv_read_bytes
            if req.cancelled:
                return _finalize_prepare(None)
            if time.monotonic() > deadline:
                return self._handle_load_timeout(req, seq, t0, l2_kv_read_total, l2_state_read_total, _finalize_prepare)

            if not br.found:
                break
            if br.index_corrupt or br.kv_corrupt or br.index is None or br.kv_bytes is None:
                self._backend.quarantine_block(namespace=ns, key=key, reason=br.detail)
                req.checksum_errors += 1
                self._metrics.inc("checksum_errors", 1)
                degraded = True
                detail = f"corrupt_kv_at_block_{idx}:{br.detail}"
                break

            # Verify parent chain continuity
            if (
                br.index.get("block_index") != idx
                or br.index.get("parent_key") != expected_parent_key
                or br.index.get("parent_chain_hash") != expected_parent_chain
            ):
                self._backend.quarantine_block(namespace=ns, key=key, reason="parent_chain_mismatch")
                req.checksum_errors += 1
                self._metrics.inc("checksum_errors", 1)
                degraded = True
                detail = f"parent_chain_mismatch_at_block_{idx}"
                break

            matched_entries.append(br.index)
            matched_kv_bytes.append(br.kv_bytes)
            matched_tiers.append(br.tier)
            expected_parent_key = key
            expected_parent_chain = br.index["chain_hash"]

        matched_blocks = len(matched_entries)
        kv_matched_tokens = matched_blocks * stride
        matched_keys = [e["key"] for e in matched_entries]

        # Determine restorable boundary R:
        # - Phase 2 Q10 default (`self._q10_mode=True`): zero-state SWA bounded replay (Appendix B.7),
        #   R_q10 = max(0, min(kv_matched_tokens - recompute_window, cap)), no State snapshot required.
        # - Phase 1 Mock (`self._q10_mode=False`): highest valid `snapshots/<key>` <= kv_matched_tokens.
        restorable_tokens = 0
        restorable_blocks = 0
        state_bytes_loaded: Optional[bytes] = None

        if self._q10_mode:
            r_raw_q10 = max(0, kv_matched_tokens - self.config.recompute_window)
            reserve = max(self._lookahead_tokens, 1)
            cap = (max(0, prompt_len - reserve) // stride) * stride
            restorable_tokens = max(0, min(r_raw_q10, cap))
            restorable_blocks = restorable_tokens // stride
        else:
            for blk_idx in range(matched_blocks - 1, -1, -1):
                if req.cancelled:
                    return _finalize_prepare(None)
                entry = matched_entries[blk_idx]
                key = entry["key"]
                if time.monotonic() > deadline:
                    return self._handle_load_timeout(req, seq, t0, l2_kv_read_total, l2_state_read_total, _finalize_prepare)
                sr = self._backend.get_snapshot(
                    namespace=ns,
                    key=key,
                    expected_kv_chain_hash=entry["chain_hash"],
                    bypass_l1=self.config.bypass_l1,
                    read_state=True,
                )
                l2_state_read_total += sr.l2_state_read_bytes
                if req.cancelled:
                    return _finalize_prepare(None)
                if time.monotonic() > deadline:
                    return self._handle_load_timeout(req, seq, t0, l2_kv_read_total, l2_state_read_total, _finalize_prepare)

                if not sr.found:
                    continue
                if sr.index_corrupt or sr.state_corrupt or sr.state_bytes is None:
                    # Isolate ONLY snapshots/<key> without touching valid KV block chain!
                    self._backend.quarantine_snapshot(namespace=ns, key=key, reason=sr.detail)
                    req.state_checksum_errors += 1
                    req.checksum_errors += 1
                    self._metrics.inc("state_checksum_errors", 1)
                    self._metrics.inc("checksum_errors", 1)
                    degraded = True
                    detail = f"corrupt_state_at_boundary_{(blk_idx + 1) * stride}:{sr.detail}"
                    continue

                restorable_blocks = blk_idx + 1
                restorable_tokens = restorable_blocks * stride
                state_bytes_loaded = sr.state_bytes
                break

            if kv_matched_tokens > restorable_tokens:
                degraded = True
                if detail == "ok":
                    detail = f"kv_only_tail_matched_{kv_matched_tokens}_restorable_{restorable_tokens}"

        # Re-check cancellation right before mutating seq / pinning (H2)
        if req.cancelled:
            l2_store_read_total = l2_kv_read_total + l2_state_read_total
            req.store_read_bytes += l2_store_read_total
            req.state_read_bytes += l2_state_read_total
            self._metrics.inc("store_read_bytes", l2_store_read_total)
            self._metrics.inc("state_read_bytes", l2_state_read_total)
            return _finalize_prepare(None)

        # Atomic restore into CacheAdapter for [0..restorable_blocks) (+ State@R in Phase 1 mock) (H7 / Phase 2 Q10)
        resumed_tokens = restorable_tokens
        keys_for_resume = matched_keys[:restorable_blocks]
        loaded_kv_bytes_total = 0
        loaded_state_bytes_total = 0
        state_restored = False
        state_restored_tokens = 0
        preallocated_by_prepare = False

        should_restore = restorable_blocks > 0 and (self._q10_mode or state_bytes_loaded is not None)
        if should_restore:
            # Phase 2 real scheduler pre-allocation: allocate physical block_table before restoring HBM blocks
            if (
                scheduler is not None
                and callable(getattr(scheduler, "try_allocate_seq", None))
                and len(getattr(seq, "block_table", ()) or ()) == 0
            ):
                try:
                    allocated = bool(scheduler.try_allocate_seq(seq))
                except Exception as exc:
                    allocated = False
                    detail = f"try_allocate_seq_error:{exc}"
                if not allocated:
                    restorable_blocks = 0
                    restorable_tokens = 0
                    resumed_tokens = 0
                    keys_for_resume = []
                    degraded = True
                    if detail == "ok":
                        detail = "try_allocate_seq_failed"
                else:
                    preallocated_by_prepare = True

        if restorable_blocks > 0 and (self._q10_mode or state_bytes_loaded is not None):
            kv_concat = b"".join(matched_kv_bytes[:restorable_blocks])
            exp_kv_size = restorable_blocks * self._cache_adapter.bytes_per_block
            exp_st_size = 0 if self._q10_mode else int(getattr(self._cache_adapter, "state_bytes", len(state_bytes_loaded or b"")))
            actual_st_size = 0 if self._q10_mode else len(state_bytes_loaded or b"")
            if len(kv_concat) != exp_kv_size or (exp_st_size > 0 and actual_st_size != exp_st_size):
                if preallocated_by_prepare and scheduler is not None and callable(getattr(scheduler, "free_seq", None)):
                    try:
                        scheduler.free_seq(seq)
                    except Exception:
                        pass
                restorable_blocks = 0
                restorable_tokens = 0
                resumed_tokens = 0
                keys_for_resume = []
                degraded = True
                detail = f"restore_size_mismatch:kv={len(kv_concat)}/{exp_kv_size},st={actual_st_size}/{exp_st_size}"
            else:
                prev_hbm_blocks = dict(getattr(seq, "hbm_blocks", {})) if hasattr(seq, "hbm_blocks") else None
                prev_hbm_state = dict(getattr(seq, "hbm_state", {})) if hasattr(seq, "hbm_state") else None
                prev_restored_blks = list(getattr(seq, "restored_blocks", [])) if hasattr(seq, "restored_blocks") else None
                prev_restored_st = getattr(seq, "restored_state_boundary", None) if hasattr(seq, "restored_state_boundary") else None
                try:
                    self._cache_adapter.restore_blocks(seq, list(range(restorable_blocks)), kv_concat)
                    loaded_kv_bytes_total = len(kv_concat)
                    if not self._q10_mode and state_bytes_loaded is not None:
                        self._cache_adapter.restore_state(seq, restorable_tokens, state_bytes_loaded)
                        loaded_state_bytes_total = len(state_bytes_loaded)
                        state_restored = True
                        state_restored_tokens = restorable_tokens
                    self._pin_keys(req, keys_for_resume)

                    # Tier hit accounting for restored blocks
                    l1_blocks = sum(1 for t in matched_tiers[:restorable_blocks] if t == "l1")
                    l2_blocks = restorable_blocks - l1_blocks
                    if l1_blocks > 0:
                        self._metrics.inc("l1_hit_blocks", l1_blocks)
                        self._metrics.inc("l1_hit_tokens", l1_blocks * stride)
                    if l2_blocks > 0:
                        self._metrics.inc("l2_hit_tokens", l2_blocks * stride)
                except Exception as exc:
                    # Atomic rollback: undo partial KV write / pre-allocated blocks and degrade cleanly to R=0 (H7)
                    if prev_hbm_blocks is not None:
                        seq.hbm_blocks = prev_hbm_blocks
                    if prev_hbm_state is not None:
                        seq.hbm_state = prev_hbm_state
                    if prev_restored_blks is not None:
                        seq.restored_blocks = prev_restored_blks
                    if hasattr(seq, "restored_state_boundary"):
                        seq.restored_state_boundary = prev_restored_st
                    if preallocated_by_prepare and scheduler is not None and callable(getattr(scheduler, "free_seq", None)):
                        try:
                            scheduler.free_seq(seq)
                        except Exception:
                            pass
                    self._release_pins(req)
                    restorable_blocks = 0
                    restorable_tokens = 0
                    resumed_tokens = 0
                    keys_for_resume = []
                    loaded_kv_bytes_total = 0
                    loaded_state_bytes_total = 0
                    state_restored = False
                    state_restored_tokens = 0
                    degraded = True
                    detail = f"restore_failed:{exc}"
        else:
            resumed_tokens = 0
            keys_for_resume = []

        # Critical invariant: seq.num_cached_tokens MUST be set to R (NEVER kv_matched_tokens)
        seq.num_cached_tokens = resumed_tokens
        if hasattr(seq, "cached_hit_tokens"):
            seq.cached_hit_tokens = resumed_tokens
        if self._q10_mode and hasattr(seq, "swa_valid_start"):
            # Triggers DeepInfer native zero-state SWA bounded replay from R_q10 (Appendix B.7)
            seq.swa_valid_start = resumed_tokens
        req.last_persisted_boundary = resumed_tokens
        req.last_staged_boundary = resumed_tokens
        if resumed_tokens > 0:
            req.persisted_blocks.update(range(resumed_tokens // stride))

        # Update per-request and global metrics (Appendix D)
        h2d_total = loaded_kv_bytes_total + loaded_state_bytes_total
        l2_store_read_total = l2_kv_read_total + l2_state_read_total
        latency_s = time.monotonic() - t0

        req.kv_matched_tokens = kv_matched_tokens
        req.matched_blocks = matched_blocks
        req.restorable_tokens = restorable_tokens
        req.resumed_tokens = resumed_tokens
        req.state_restored = state_restored
        req.state_restored_tokens = state_restored_tokens
        req.store_read_bytes += l2_store_read_total
        req.state_read_bytes += l2_state_read_total
        req.h2d_bytes += h2d_total

        self._metrics.inc("kv_matched_tokens", kv_matched_tokens)
        self._metrics.inc("matched_blocks", matched_blocks)
        self._metrics.inc("hit_tokens", restorable_tokens)
        self._metrics.inc("resumed_tokens", resumed_tokens)
        if restorable_tokens > 0:
            self._metrics.inc("hit_requests", 1)
        if state_restored:
            self._metrics.inc("state_restored_requests", 1)
            self._metrics.inc("state_restored_tokens", state_restored_tokens)
        self._metrics.inc("store_read_bytes", l2_store_read_total)
        self._metrics.inc("state_read_bytes", l2_state_read_total)
        self._metrics.inc("h2d_bytes", h2d_total)
        self._metrics.observe("load_duration", latency_s)

        return _finalize_prepare(
            PrepareResult(
                request_id=req_id,
                kv_matched_tokens=kv_matched_tokens,
                matched_blocks=matched_blocks,
                block_keys=matched_keys,
                restorable_tokens=restorable_tokens,
                resumed_tokens=resumed_tokens,
                block_keys_for_resume=keys_for_resume,
                state_restored=state_restored,
                state_restored_tokens=state_restored_tokens,
                loaded_kv_bytes=loaded_kv_bytes_total,
                loaded_state_bytes=loaded_state_bytes_total,
                load_latency_s=latency_s,
                degraded=degraded,
                detail=detail if kv_matched_tokens > 0 or degraded else "miss",
            )
        )

    def _estimate_r_candidate(self, ns: str, prefix_chain: list[tuple[str, str]], prompt_len: int = 0) -> int:
        assert self._backend is not None
        stride = self.config.stride
        matched_indices: list[tuple[int, str, str]] = []
        for idx, (key, _phash) in enumerate(prefix_chain):
            entry = self._backend.get_index(namespace=ns, key=key)
            if entry is None:
                break
            matched_indices.append((idx, key, entry["chain_hash"]))
        if self._q10_mode:
            kv_matched = len(matched_indices) * stride
            r_raw = max(0, kv_matched - self.config.recompute_window)
            if prompt_len > 0:
                reserve = max(self._lookahead_tokens, 1)
                cap = (max(0, prompt_len - reserve) // stride) * stride
                return max(0, min(r_raw, cap))
            return r_raw
        for idx, key, c_hash in reversed(matched_indices):
            snap = self._backend.get_snapshot_index(namespace=ns, key=key)
            if snap is not None and snap.get("kv_chain_hash") == c_hash:
                return (idx + 1) * stride
        return 0

    def _handle_load_timeout(
        self,
        req: _RequestState,
        seq: Any,
        t0: float,
        l2_kv_read_total: int = 0,
        l2_state_read_total: int = 0,
        finalize_fn: Any = None,
    ) -> PrepareResult:
        seq.num_cached_tokens = 0
        req.last_persisted_boundary = 0
        req.last_staged_boundary = 0
        req.load_timeouts += 1
        l2_total = l2_kv_read_total + l2_state_read_total
        req.store_read_bytes += l2_total
        req.state_read_bytes += l2_state_read_total
        self._metrics.inc("load_timeouts", 1)
        self._metrics.inc("store_read_bytes", l2_total)
        self._metrics.inc("state_read_bytes", l2_state_read_total)
        latency_s = time.monotonic() - t0
        self._metrics.observe("load_duration", latency_s)
        res = PrepareResult(
            request_id=req.request_id,
            kv_matched_tokens=0,
            matched_blocks=0,
            block_keys=[],
            restorable_tokens=0,
            resumed_tokens=0,
            block_keys_for_resume=[],
            state_restored=False,
            state_restored_tokens=0,
            loaded_kv_bytes=0,
            loaded_state_bytes=0,
            load_latency_s=latency_s,
            degraded=True,
            detail="load_timeout",
        )
        if finalize_fn is not None:
            return finalize_fn(res)
        req.prepare_result = res
        with self._lock:
            req.state = STATE_PREPARED
            self._requests[req.request_id] = req
        return res

    def _get_req(self, seq_or_id: Any) -> _RequestState:
        req_id = seq_or_id if isinstance(seq_or_id, str) else str(getattr(seq_or_id, "request_id"))
        with self._lock:
            req = self._requests.get(req_id)
        if req is None:
            raise SpiError(ERR_INVALID_STATE, f"Unknown request_id={req_id!r}", fail_closed=False)
        return req

    def before_prefill(self, seq: Any, query_len: int, end: int) -> None:
        self._require_ready()
        req = self._get_req(seq)
        self._trace("before_prefill", request_id=req.request_id, query_len=query_len, end=end)
        if req.state not in (STATE_PREPARED, STATE_PREFILLING):
            raise SpiError(
                ERR_INVALID_STATE,
                f"before_prefill invalid in state {req.state} for {req.request_id!r}",
                fail_closed=False,
            )
        req.state = STATE_PREFILLING
        # CRITICAL (Appendix A.4): reset ONLY per-chunk temporary buffer; DO NOT clear staged_prefill_snapshots!
        req.chunk_temp_buffer = {"query_len": int(query_len), "end": int(end), "prefix_len": int(end) - int(query_len)}

    def stage_prefill(self, seq: Any, end: int) -> None:
        self._require_ready()
        req = self._get_req(seq)
        self._trace("stage_prefill", request_id=req.request_id, end=end)
        if req.state != STATE_PREFILLING:
            raise SpiError(
                ERR_INVALID_STATE,
                f"stage_prefill invalid in state {req.state} for {req.request_id!r}",
                fail_closed=False,
            )
        if not self._prefix_cache_enabled or self._cache_adapter is None:
            return
        if req.prompt_len < self.config.persist_token_threshold:
            return
        self._stage_prefill_up_to(req, seq, end=int(end))

    def _stage_prefill_up_to(self, req: _RequestState, seq: Any, *, end: int) -> None:
        assert self._cache_adapter is not None
        stride = self.config.stride
        usable = max(0, req.prompt_len - self._effective_keep_tokens)
        kv_cap = (usable // stride) * stride
        if kv_cap <= 0:
            return
        snapshot_pts = plan_snapshots(
            req.prompt_len,
            keep_tokens=self._effective_keep_tokens,
            stride=stride,
            snapshot_interval_tokens=self.config.snapshot_interval_tokens,
            kv_matched_tokens=req.kv_matched_tokens,
            chunk_checkpoints=req.saved_chunk_checkpoints,
        )
        # Stage every planned snapshot boundary reached by `end` that hasn't been staged yet
        all_tokens = _extract_prompt_tokens(seq)
        for boundary in snapshot_pts:
            if boundary <= req.last_staged_boundary:
                continue
            if boundary > min(end, kv_cap):
                break
            start_blk = 0  # Capture any blocks from last_staged_boundary..boundary; also ensure 0..start exist
            # Note: blocks [0..last_staged_boundary//128) were either already restored from L2 or staged earlier.
            # However if kv_matched > R and earlier blocks weren't staged in this req, start from 0 for missing ones.
            start_blk = req.last_staged_boundary // stride
            end_blk = boundary // stride
            block_indices = list(range(start_blk, end_blk))
            kv_data = self._cache_adapter.capture_blocks(seq, block_indices) if block_indices else b""
            state_data = b"" if self._q10_mode else self._cache_adapter.capture_state(seq, boundary)

            kv_buf = self._cache_adapter.allocate_host_buffer(len(kv_data))
            try:
                kv_buf.data[:] = kv_data
                st_buf = self._cache_adapter.allocate_host_buffer(len(state_data))
                st_buf.data[:] = state_data
            except BaseException:
                self._cache_adapter.release_host_buffer(kv_buf)
                raise

            ev = self._cache_adapter.new_event()
            self._cache_adapter.record_event(ev)

            d2h = len(kv_data) + len(state_data)
            req.d2h_bytes += d2h
            self._metrics.inc("d2h_bytes", d2h)

            req.staged_prefill_snapshots.append(
                _StagedSnapshot(
                    boundary=boundary,
                    start_block_idx=start_blk,
                    end_block_idx=end_blk,
                    kv_buffer=kv_buf,
                    state_buffer=st_buf,
                    event=ev,
                    token_ids_snapshot=all_tokens[:boundary],
                    is_decode=False,
                )
            )
            req.last_staged_boundary = boundary

    def after_prefill(self, seq: Any, query_len: int, end: int) -> None:
        self._require_ready()
        req = self._get_req(seq)
        self._trace("after_prefill", request_id=req.request_id, query_len=query_len, end=end)
        # Allow PREPARED -> DECODING for full-hit (R0 == L, query_len == 0) per Appendix A.5
        if req.state == STATE_PREPARED:
            if query_len != 0 or req.resumed_tokens != req.prompt_len:
                raise SpiError(
                    ERR_INVALID_STATE,
                    f"after_prefill from PREPARED only allowed on full hit (R0==L, query_len==0), got R0={req.resumed_tokens}, L={req.prompt_len}, query_len={query_len}",
                    fail_closed=False,
                )
        elif req.state != STATE_PREFILLING:
            raise SpiError(
                ERR_INVALID_STATE,
                f"after_prefill invalid in state {req.state} for {req.request_id!r}",
                fail_closed=False,
            )

        req.state = STATE_DECODING
        req.chunk_temp_buffer = None

        if not self._prefix_cache_enabled or self._backend is None or self._optio is None or self._cache_adapter is None:
            self._release_staged_buffers(req)
            return

        # persist_token_threshold: L < threshold skips persistence; L >= threshold persists (FR-01)
        if req.prompt_len < self.config.persist_token_threshold:
            self._release_staged_buffers(req)
            return

        # Ensure final planned boundary is staged if not yet staged
        if req.prompt_len > req.last_staged_boundary:
            self._stage_prefill_up_to(req, seq, end=int(end))

        staged = list(req.staged_prefill_snapshots)
        req.staged_prefill_snapshots.clear()
        for idx_s, snap in enumerate(staged):
            try:
                self._submit_staged_snapshot(req, snap)
            except BaseException:
                for rem_snap in staged[idx_s:]:
                    self._release_single_snapshot(rem_snap)
                raise

    def stage_decode(self, seq: Any, end: int) -> None:
        """P1-ext ZOS decode snapshot staging (Appendix A.4)."""
        self._require_ready()
        req = self._get_req(seq)
        self._trace("stage_decode", request_id=req.request_id, end=end)
        if req.state != STATE_DECODING:
            raise SpiError(
                ERR_INVALID_STATE,
                f"stage_decode invalid in state {req.state} for {req.request_id!r}",
                fail_closed=False,
            )
        if not self._prefix_cache_enabled or self._cache_adapter is None:
            return
        if end < self.config.persist_token_threshold:
            return

        # Appendix A.4 exact ZOS guard: only stage when num_cached_tokens == get_len() == end
        seq_len = int(seq.get_len())
        committed = int(getattr(seq, "num_cached_tokens", -1))
        if committed != seq_len or seq_len != int(end):
            return

        stride = self.config.stride
        boundary = compute_decode_persist_boundary(int(end), keep_tokens=self._effective_keep_tokens, stride=stride)
        if boundary <= req.last_persisted_boundary or boundary <= req.last_staged_boundary:
            return

        # If a previous decode snapshot wasn't submitted yet, wait its DMA & release before replacing
        if req.staged_decode_snapshot is not None:
            prev_dec = req.staged_decode_snapshot
            req.staged_decode_snapshot = None
            self._release_single_snapshot(prev_dec)

        # Use last_staged_boundary (not last_persisted_boundary) so slow async writes never re-capture/double-count (M2)
        start_blk = req.last_staged_boundary // stride
        end_blk = boundary // stride
        block_indices = list(range(start_blk, end_blk))
        kv_data = self._cache_adapter.capture_blocks(seq, block_indices) if block_indices else b""
        state_data = b"" if self._q10_mode else self._cache_adapter.capture_state(seq, boundary)

        kv_buf = self._cache_adapter.allocate_host_buffer(len(kv_data))
        try:
            kv_buf.data[:] = kv_data
            st_buf = self._cache_adapter.allocate_host_buffer(len(state_data))
            st_buf.data[:] = state_data
        except BaseException:
            self._cache_adapter.release_host_buffer(kv_buf)
            raise

        ev = self._cache_adapter.new_event()
        self._cache_adapter.record_event(ev)

        d2h = len(kv_data) + len(state_data)
        req.d2h_bytes += d2h
        self._metrics.inc("d2h_bytes", d2h)

        all_tokens = _extract_all_tokens(seq)
        req.staged_decode_snapshot = _StagedSnapshot(
            boundary=boundary,
            start_block_idx=start_blk,
            end_block_idx=end_blk,
            kv_buffer=kv_buf,
            state_buffer=st_buf,
            event=ev,
            token_ids_snapshot=all_tokens[:boundary],
            is_decode=True,
        )
        req.last_staged_boundary = boundary

    def after_decode(self, seq: Any) -> None:
        """P1-ext ZOS decode snapshot commit (Appendix A.4)."""
        self._require_ready()
        req = self._get_req(seq)
        self._trace("after_decode", request_id=req.request_id)
        if req.state != STATE_DECODING:
            raise SpiError(
                ERR_INVALID_STATE,
                f"after_decode invalid in state {req.state} for {req.request_id!r}",
                fail_closed=False,
            )
        snap = req.staged_decode_snapshot
        req.staged_decode_snapshot = None
        if snap is None:
            return
        if not self._prefix_cache_enabled or self._backend is None or self._optio is None:
            self._release_single_snapshot(snap)
            return
        try:
            self._submit_staged_snapshot(req, snap)
        except BaseException:
            self._release_single_snapshot(snap)
            raise

    def _submit_staged_snapshot(self, req: _RequestState, snap: _StagedSnapshot) -> None:
        assert self._backend is not None and self._optio is not None and self._cache_adapter is not None
        stride = self.config.stride
        bsize = self._cache_adapter.bytes_per_block
        chain = compute_prefix_chain(
            snap.token_ids_snapshot,
            namespace=req.namespace,
            tenant_id=req.tenant_id,
            keep_tokens=0,  # token_ids_snapshot is already sliced to `boundary`
            stride=stride,
            media_digest=req.media_digest,
        )
        ns = req.namespace
        tenant_id = req.tenant_id
        kv_format_ver = self.kv_format_version
        backend = self._backend
        t_submit = time.monotonic()

        def _io_fn() -> dict[str, Any]:
            kv_written_total = 0
            st_written_total = 0
            parent_key = ""
            parent_chain_hash = root_parent_chain_hash(ns)

            # Ensure chain[0..snap.end_block_idx) all exist with verified parent_chain_hash
            for blk_idx in range(snap.end_block_idx):
                key, phash = chain[blk_idx]
                if blk_idx < snap.start_block_idx:
                    existing_idx = backend.get_index(namespace=ns, key=key)
                    if existing_idx is None:
                        return {"ok": False, "kv_written": kv_written_total, "state_written": 0, "reason": f"missing_parent_{blk_idx}"}
                    parent_key = key
                    parent_chain_hash = existing_idx["chain_hash"]
                    continue

                rel_idx = blk_idx - snap.start_block_idx
                blk_bytes = bytes(snap.kv_buffer.data[rel_idx * bsize : (rel_idx + 1) * bsize])
                pub_res, idx_entry, kv_w = backend.put_block(
                    namespace=ns,
                    tenant_id=tenant_id,
                    key=key,
                    block_index=blk_idx,
                    prefix_hash=phash,
                    parent_key=parent_key,
                    parent_chain_hash=parent_chain_hash,
                    kv_bytes=blk_bytes,
                    kv_format_version=kv_format_ver,
                )
                if pub_res.status != "ok" or idx_entry is None:
                    return {"ok": False, "kv_written": kv_written_total, "state_written": 0, "reason": pub_res.code or "put_block_failed"}
                kv_written_total += kv_w
                parent_key = key
                parent_chain_hash = idx_entry["chain_hash"]

            # Publish independent snapshot State index (`snapshots/<last_key>`) only in non-Q10 mode (Phase 1 mock / opt-in State)
            if not self._q10_mode:
                last_key = chain[snap.end_block_idx - 1][0]
                pub_snap, _snap_entry, st_w = backend.put_snapshot(
                    namespace=ns,
                    tenant_id=tenant_id,
                    key=last_key,
                    snapshot_boundary=snap.boundary,
                    kv_chain_hash=parent_chain_hash,
                    state_bytes=bytes(snap.state_buffer.data),
                )
                if pub_snap.status != "ok":
                    return {"ok": False, "kv_written": kv_written_total, "state_written": 0, "reason": pub_snap.code or "put_snapshot_failed"}
                st_written_total += st_w
            return {
                "ok": True,
                "kv_written": kv_written_total,
                "state_written": st_written_total,
                "boundary": snap.boundary,
                "start_block_idx": snap.start_block_idx,
                "end_block_idx": snap.end_block_idx,
                "is_decode": snap.is_decode,
            }

        def _on_done(ok: bool, res: dict[str, Any], _err: Optional[BaseException]) -> None:
            elapsed = time.monotonic() - t_submit
            self._metrics.observe("save_duration", elapsed)
            if ok and res.get("ok"):
                kv_w = int(res.get("kv_written", 0))
                st_w = int(res.get("state_written", 0))
                total_w = kv_w + st_w
                s_blk = int(res.get("start_block_idx", 0))
                e_blk = int(res.get("end_block_idx", 0))
                with self._lock:
                    req.store_write_bytes += total_w
                    req.state_write_bytes += st_w
                    new_blocks = [b for b in range(s_blk, e_blk) if b not in req.persisted_blocks]
                    req.persisted_blocks.update(new_blocks)
                    req.saved_tokens += len(new_blocks) * stride
                    if int(res.get("boundary", 0)) > req.last_persisted_boundary:
                        req.last_persisted_boundary = int(res["boundary"])
                    if res.get("is_decode"):
                        req.decode_checkpoints += 1
                        self._metrics.inc("decode_checkpoints", 1)
                self._metrics.inc("store_write_bytes", total_w)
                self._metrics.inc("state_write_bytes", st_w)
            else:
                with self._lock:
                    req.dropped_writes += 1
                self._metrics.inc("backpressure_drops", 1)

        accepted = self._optio.submit_write(
            req.request_id,
            _io_fn,
            event=snap.event,
            host_buffers=(snap.kv_buffer, snap.state_buffer),
            on_done=_on_done,
        )
        if not accepted:
            with self._lock:
                req.dropped_writes += 1
            self._metrics.inc("backpressure_drops", 1)

    def export_handoff(self, seq: Any, handoff_req: HandoffRequest) -> HandoffArtifact:
        raise SpiError(
            ERR_HANDOFF_NOT_ENABLED,
            "P/D handoff (export_handoff) is not enabled in Phase 1/2 (planned for Phase 3).",
            retryable=False,
            fail_closed=False,
        )

    def import_handoff(self, seq: Any, scheduler: Any, handoff_meta: Any) -> ImportResult:
        raise SpiError(
            ERR_HANDOFF_NOT_ENABLED,
            "P/D handoff (import_handoff) is not enabled in Phase 1/2 (planned for Phase 3).",
            retryable=False,
            fail_closed=False,
        )

    def _cache_finished_stats_locked(self, request_id: str, stats: dict[str, Any]) -> None:
        self._finished_stats_cache[request_id] = dict(stats)
        self._finished_stats_cache.move_to_end(request_id)
        while len(self._finished_stats_cache) > self._max_finished_cache:
            self._finished_stats_cache.popitem(last=False)

    def cancel(self, request_id: str) -> WaitHandle:
        self._trace("cancel", request_id=request_id)
        with self._lock:
            if self._closed:
                raise SpiError(ERR_INVALID_STATE, "cancel() called after connector close()", fail_closed=False)
            req = self._requests.get(request_id)
            if req is None:
                if request_id in self._finished_stats_cache:
                    return WaitHandle(done=True, result={"request_id": request_id, "already_terminal": True})
                return WaitHandle(done=True, result={"request_id": request_id, "unknown": True})
            if req.state in TERMINAL_STATES:
                return req.cancel_handle or WaitHandle(done=True, result={"request_id": request_id, "already_terminal": True})
            if req.state == STATE_CANCELLING and req.cancel_handle is not None:
                return req.cancel_handle

            was_init = req.state == STATE_INIT
            req.state = STATE_CANCELLING
            req.cancelled = True
            if was_init:
                # Request is still inside prepare(); WaitHandle will be completed when prepare() unwinds (H2)
                handle = WaitHandle(done=False)
                req.cancel_handle = handle
                return handle
            snaps_to_release = list(req.staged_prefill_snapshots)
            req.staged_prefill_snapshots.clear()
            dec_to_release = req.staged_decode_snapshot
            req.staged_decode_snapshot = None

        # Wait for staged DMA events & release buffers outside lock (H1)
        for snap in snaps_to_release:
            self._release_single_snapshot(snap)
        if dec_to_release is not None:
            self._release_single_snapshot(dec_to_release)

        def _on_pins_released() -> None:
            self._release_pins(req)
            with self._lock:
                req.state = STATE_CANCELLED

        if self._optio is not None:
            handle = self._optio.cancel_request(request_id, release_pins_cb=_on_pins_released)
        else:
            _on_pins_released()
            handle = WaitHandle(done=True, result={"request_id": request_id, "cancelled": True})

        with self._lock:
            req.cancel_handle = handle
        return handle

    def finish(self, request_id: str, *, wait_writes: bool = False) -> dict[str, Any]:
        self._trace("finish", request_id=request_id, wait_writes=wait_writes)
        with self._lock:
            if self._closed:
                raise SpiError(ERR_INVALID_STATE, "finish() called after connector close()", fail_closed=False)
            cached = self._finished_stats_cache.get(request_id)
            if cached is not None and request_id not in self._requests:
                return dict(cached)
            req = self._requests.get(request_id)
            if req is None:
                raise SpiError(ERR_INVALID_STATE, f"finish() called for unknown request_id={request_id!r}", fail_closed=False)
            if req.finish_stats is not None:
                return dict(req.finish_stats)
            if req.state == STATE_INIT:
                # If finish() is called while prepare() is still running, mark cancelled so prepare unwinds cleanly
                req.cancelled = True
                if req.cancel_handle is None:
                    req.cancel_handle = WaitHandle(done=False)
                init_wait = req.cancel_handle
            else:
                init_wait = None
            if req.state not in TERMINAL_STATES:
                req.state = STATE_FINISHING
            snaps_to_release = list(req.staged_prefill_snapshots)
            req.staged_prefill_snapshots.clear()
            dec_to_release = req.staged_decode_snapshot
            req.staged_decode_snapshot = None

        if init_wait is not None:
            init_wait.wait(timeout=float(self.config.timeout_ms) / 1000.0)
        for snap in snaps_to_release:
            self._release_single_snapshot(snap)
        if dec_to_release is not None:
            self._release_single_snapshot(dec_to_release)

        req_settled = True
        if self._optio is not None:
            req_settled = self._optio.wait_request(
                request_id,
                wait_queued=wait_writes,
                timeout=float(self.config.timeout_ms) / 1000.0,
            )

        # Only release pins if this request's inflight tasks actually finished (M1)
        if req_settled:
            self._release_pins(req)

        pending_at_finish = self._optio.pending_writes if self._optio is not None else 0
        elapsed_s = time.monotonic() - req.created_at
        # Appendix A.7 exact per-request stats fields
        per_req_stats: dict[str, Any] = {
            "request_id": req.request_id,
            "tenant_id": req.tenant_id,
            "query_tokens": req.prompt_len,
            "usable_query_tokens": req.usable_query_tokens,
            "kv_matched_tokens": req.kv_matched_tokens,
            "matched_blocks": req.matched_blocks,
            "restorable_tokens": req.restorable_tokens,
            "resumed_tokens": req.resumed_tokens,
            "hit_tokens": req.restorable_tokens,
            "hit_requests": 1 if req.restorable_tokens > 0 else 0,
            "saved_tokens": req.saved_tokens,
            "store_read_bytes": req.store_read_bytes,
            "store_write_bytes": req.store_write_bytes,
            "state_read_bytes": req.state_read_bytes,
            "state_write_bytes": req.state_write_bytes,
            "state_restored": bool(req.state_restored),
            "state_restored_tokens": int(req.state_restored_tokens),
            "h2d_bytes": req.h2d_bytes,
            "d2h_bytes": req.d2h_bytes,
            "decode_checkpoints": req.decode_checkpoints,
            "dropped_writes": req.dropped_writes,
            "load_timeouts": req.load_timeouts,
            "checksum_errors": req.checksum_errors,
            "state_checksum_errors": req.state_checksum_errors,
            "pending_writes_at_finish": pending_at_finish,
            "cancelled": req.cancelled,
            "elapsed_s": round(elapsed_s, 6),
            "handoff": None,
        }
        with self._lock:
            if req_settled:
                if not req.cancelled:
                    req.state = STATE_FINISHED
                req.finish_stats = per_req_stats
                self._cache_finished_stats_locked(request_id, per_req_stats)
                # Evict active _RequestState so memory stays O(active) and request_id can be reused (H3)
                self._requests.pop(request_id, None)
                if self._optio is not None:
                    self._optio.clear_request(request_id)
        return dict(per_req_stats)

    def stats(self) -> dict[str, Any]:
        return self._metrics.stats(
            extra_gauges={
                "active_pins": len(self._pin_refcounts),
            }
        )

    def render_prometheus(self) -> str:
        return self._metrics.render_prometheus()

    def drain(self, timeout: Optional[float] = None) -> bool:
        """Non-SPI ops/test helper: wait until OptIO pending_writes == 0 (Appendix A.5)."""
        if self._optio is None:
            return True
        return self._optio.drain(timeout=timeout)

    def clear_l1(self) -> None:
        if self._backend is not None:
            self._backend.clear_l1()

    def close(self) -> None:
        self._trace("close")
        with self._lock:
            if self._closed:
                return
            self._closed = True
            active_reqs = list(self._requests.values())

        # 1. Wait & release any uncommitted staged DMA buffers
        for req in active_reqs:
            self._release_staged_buffers(req)
        # 2. Drain & close OptIO FIRST so in-flight writes finish BEFORE pins are released (M1)
        if self._optio is not None:
            self._optio.close()
        # 3. Release pins & clear all per-request state (H3)
        for req in active_reqs:
            self._release_pins(req)
        with self._lock:
            self._requests.clear()
            self._finished_stats_cache.clear()
            self._pin_refcounts.clear()
