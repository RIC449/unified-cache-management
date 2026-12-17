"""Metrics collector & Prometheus text exporter aligned with PRD_UCM Appendix D.

Strict Appendix D rules:
- Only `ucm:total_prefix_query_tokens_total` (`query_tokens`) and
  `ucm:total_prefix_query_blocks_total` (`query_blocks`) reuse UCM names.
- All adapter-owned metrics use `ucm:deepinfer_*`.
- NEVER misuses `ucm:ucm_hit_tokens_total`, `ucm:load_bytes_total`,
  `ucm:save_bytes_total`, or `ucm:posix_store_used_bytes`.
- `stats()` exposes both `hit_tokens` and `restorable_tokens` (= R) for compatibility;
  Prometheus exports a single `ucm:deepinfer_restorable_tokens_total` counter.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

DEFAULT_DURATION_BUCKETS: tuple[float, ...] = (
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)


@dataclass
class _HistogramData:
    buckets: tuple[float, ...] = DEFAULT_DURATION_BUCKETS
    counts: list[int] = field(default_factory=list)
    total_count: int = 0
    total_sum: float = 0.0

    def __post_init__(self) -> None:
        if not self.counts:
            self.counts = [0] * (len(self.buckets) + 1)

    def observe(self, value_s: float) -> None:
        v = max(0.0, float(value_s))
        self.total_count += 1
        self.total_sum += v
        for idx, bound in enumerate(self.buckets):
            if v <= bound:
                self.counts[idx] += 1
        self.counts[-1] += 1  # +Inf

    def summary(self) -> dict[str, Any]:
        return {
            "count": self.total_count,
            "sum_s": round(self.total_sum, 6),
            "avg_s": round(self.total_sum / self.total_count, 6) if self.total_count > 0 else 0.0,
        }


# Appendix D normative counter & gauge mapping
COUNTER_MAP: tuple[tuple[str, str, str], ...] = (
    ("query_tokens", "ucm:total_prefix_query_tokens_total", "Total prompt tokens L queried."),
    ("usable_query_tokens", "ucm:deepinfer_usable_query_tokens_total", "Total usable query tokens max(0, L - keep_tokens)."),
    ("query_blocks", "ucm:total_prefix_query_blocks_total", "Total prompt blocks L // block_size queried."),
    ("kv_matched_tokens", "ucm:deepinfer_kv_matched_tokens_total", "Contiguous valid KV block prefix tokens."),
    ("hit_tokens", "ucm:deepinfer_restorable_tokens_total", "Restorable prefix boundary tokens R."),
    ("resumed_tokens", "ucm:deepinfer_resumed_tokens_total", "Resumed tokens set to seq.num_cached_tokens."),
    ("hit_requests", "ucm:deepinfer_prefix_hit_requests_total", "Requests with R > 0."),
    ("matched_blocks", "ucm:deepinfer_matched_blocks_total", "Contiguous valid KV blocks matched."),
    ("store_read_bytes", "ucm:deepinfer_store_read_bytes_total", "KV+State bytes read from L2 POSIX store."),
    ("store_write_bytes", "ucm:deepinfer_store_write_bytes_total", "KV+State bytes committed to L2 POSIX store."),
    ("h2d_bytes", "ucm:deepinfer_h2d_bytes_total", "Host-to-Device bytes restored."),
    ("d2h_bytes", "ucm:deepinfer_d2h_bytes_total", "Device-to-Host bytes captured."),
    ("state_restored_requests", "ucm:deepinfer_state_restored_requests_total", "Requests that restored valid State."),
    ("state_restored_tokens", "ucm:deepinfer_state_restored_tokens_total", "Tokens whose State snapshot was restored."),
    ("state_read_bytes", "ucm:deepinfer_state_read_bytes_total", "L2 State bytes read (subset of store_read_bytes)."),
    ("state_write_bytes", "ucm:deepinfer_state_write_bytes_total", "L2 State bytes written (subset of store_write_bytes)."),
    ("state_checksum_errors", "ucm:deepinfer_state_checksum_errors_total", "State checksum failures quarantined."),
    ("checksum_errors", "ucm:deepinfer_checksum_errors_total", "Total KV+State checksum failures quarantined."),
    ("backpressure_drops", "ucm:deepinfer_backpressure_drops_total", "Optional writes dropped under backpressure."),
    ("load_timeouts", "ucm:deepinfer_load_timeouts_total", "Optional prefix loads aborted on timeout."),
    ("recovered_orphans", "ucm:deepinfer_recovered_orphans_total", "Orphan/broken files cleaned during recovery."),
    ("decode_checkpoints", "ucm:deepinfer_decode_checkpoints_total", "ZOS decode checkpoints committed (P1-ext)."),
    ("l1_hit_tokens", "ucm:deepinfer_l1_hit_tokens_total", "Tokens served from L1 DRAM cache."),
    ("l1_hit_blocks", "ucm:deepinfer_l1_hit_blocks_total", "Blocks served from L1 DRAM cache."),
    ("l2_hit_tokens", "ucm:deepinfer_l2_hit_tokens_total", "Tokens served from L2 POSIX store."),
)

GAUGE_MAP: tuple[tuple[str, str, str], ...] = (
    ("pending_writes", "ucm:deepinfer_pending_writes", "Current pending write tasks in OptIO."),
    ("store_used_bytes", "ucm:deepinfer_store_used_bytes", "Adapter-owned L2 store disk usage in bytes."),
    ("quarantined_tasks", "ucm:deepinfer_quarantined_tasks", "In-flight tasks in cancel quarantine."),
    ("leaked_buffers", "ucm:deepinfer_leaked_buffers", "Outstanding unreturned host buffers."),
    ("prefix_cache_enabled", "ucm:deepinfer_prefix_cache_enabled", "Prefix cache enabled state (1 or 0)."),
)

HISTOGRAM_MAP: tuple[tuple[str, str, str], ...] = (
    ("save_duration", "ucm:deepinfer_save_duration_seconds", "Optional write submission/persistence duration in seconds."),
    ("load_duration", "ucm:deepinfer_load_duration_seconds", "Optional prefix load and restore duration in seconds."),
)


class MetricsCollector:
    """Thread-safe metrics registry producing both `stats()` dict and Prometheus text."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._counters: dict[str, int] = {k: 0 for k, _, _ in COUNTER_MAP}
        self._histograms: dict[str, _HistogramData] = {k: _HistogramData() for k, _, _ in HISTOGRAM_MAP}
        self._gauge_providers: dict[str, Callable[[], int]] = {}
        self._static_gauges: dict[str, int] = {k: 0 for k, _, _ in GAUGE_MAP}

    def inc(self, key: str, delta: int = 1) -> None:
        if delta == 0:
            return
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + int(delta)

    def observe(self, key: str, value_s: float) -> None:
        with self._lock:
            self._histograms[key].observe(value_s)

    def set_gauge(self, key: str, value: int) -> None:
        with self._lock:
            self._static_gauges[key] = int(value)

    def bind_gauge(self, key: str, provider: Callable[[], int]) -> None:
        with self._lock:
            self._gauge_providers[key] = provider

    def _read_gauges(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for k, _, _ in GAUGE_MAP:
            prov = self._gauge_providers.get(k)
            if prov is not None:
                try:
                    out[k] = int(prov())
                except Exception:
                    out[k] = self._static_gauges.get(k, 0)
            else:
                out[k] = self._static_gauges.get(k, 0)
        return out

    def stats(self, *, extra_gauges: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        with self._lock:
            snap: dict[str, Any] = dict(self._counters)
            # Compatibility alias: restorable_tokens == hit_tokens == R
            snap["restorable_tokens"] = snap["hit_tokens"]
            gauges = self._read_gauges()
            snap.update(gauges)
            snap["prefix_cache_enabled"] = bool(gauges["prefix_cache_enabled"])
            snap["save_duration"] = self._histograms["save_duration"].summary()
            snap["load_duration"] = self._histograms["load_duration"].summary()
            if extra_gauges:
                snap.update(extra_gauges)
            return snap

    def render_prometheus(self) -> str:
        """Render Appendix D Prometheus exposition text."""
        lines: list[str] = []
        with self._lock:
            gauges = self._read_gauges()
            for stat_key, prom_name, help_text in COUNTER_MAP:
                lines.append(f"# HELP {prom_name} {help_text}")
                lines.append(f"# TYPE {prom_name} counter")
                lines.append(f"{prom_name} {self._counters.get(stat_key, 0)}")

            for stat_key, prom_name, help_text in GAUGE_MAP:
                lines.append(f"# HELP {prom_name} {help_text}")
                lines.append(f"# TYPE {prom_name} gauge")
                lines.append(f"{prom_name} {gauges.get(stat_key, 0)}")

            for stat_key, prom_name, help_text in HISTOGRAM_MAP:
                h = self._histograms[stat_key]
                lines.append(f"# HELP {prom_name} {help_text}")
                lines.append(f"# TYPE {prom_name} histogram")
                for idx, bound in enumerate(h.buckets):
                    lines.append(f'{prom_name}_bucket{{le="{bound}"}} {h.counts[idx]}')
                lines.append(f'{prom_name}_bucket{{le="+Inf"}} {h.counts[-1]}')
                lines.append(f"{prom_name}_sum {h.total_sum:.6f}")
                lines.append(f"{prom_name}_count {h.total_count}")
        return "\n".join(lines) + "\n"
