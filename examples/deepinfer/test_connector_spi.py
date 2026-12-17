"""Authoritative dual-repo SPI v1.0 contract & connector lifecycle test suite (D-P1-03 / U-P1-08 / U-P1-11)."""

from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path

import pytest

from _bootstrap import ensure_paths

ensure_paths()

import deepinfer.serving.spi as deep_spi  # noqa: E402
import ucm.integration.deepinfer.spi as ucm_spi  # noqa: E402
from deepinfer.serving.engine_core.loop import NormalEngineLoop, NormalServingRequest  # noqa: E402
from deepinfer.serving.kv_transfer import KVTransferConfig  # noqa: E402
from deepinfer.serving.mock_engine import MockCacheConfig, MockCacheEngine, MockSamplingParams  # noqa: E402
from deepinfer.serving.spi import load_kv_connector, verify_connector_contract  # noqa: E402
from ucm.integration.deepinfer.spi import (  # noqa: E402
    ERR_HANDOFF_NOT_ENABLED,
    ERR_INVALID_STATE,
    ERR_SPI_VERSION_MISMATCH,
    ERR_STORAGE_UNAVAILABLE,
    HandoffRequest,
    SpiError,
)
from ucm.integration.deepinfer.testing import create_mock_model_dir, make_local_mock_config  # noqa: E402
from ucm.integration.deepinfer.ucm_block_hasher import compute_prefix_chain  # noqa: E402
from ucm.integration.deepinfer.ucm_connector import DeepInferConnector  # noqa: E402
from ucm.integration.deepinfer.ucm_store import PosixBlockStore, TieredBackend  # noqa: E402

FORBIDDEN_VLLM_METRICS = (
    "ucm:ucm_hit_tokens_total",
    "ucm:load_bytes_total",
    "ucm:save_bytes_total",
    "ucm:posix_store_used_bytes",
    "ucm:deepinfer_hit_tokens_total",
)


def test_dual_repo_spi_contract_exact_parity() -> None:
    """Assert UCM `spi.py` and DeepInfer `spi.py` define identical constants, 21 error codes, dataclasses, and 13 methods."""
    assert ucm_spi.SPI_VERSION == deep_spi.SPI_VERSION == "1.0"
    assert ucm_spi.KV_FORMAT_VERSION == deep_spi.KV_FORMAT_VERSION == "UCM-DI-KV-v1"
    assert ucm_spi.INDEX_SCHEMA_VERSION == deep_spi.INDEX_SCHEMA_VERSION == "ucm-di-index-v1"
    assert ucm_spi.SNAPSHOT_SCHEMA_VERSION == deep_spi.SNAPSHOT_SCHEMA_VERSION == "ucm-di-snapshot-v1"
    assert ucm_spi.ERROR_CODES == deep_spi.ERROR_CODES
    assert len(ucm_spi.ERROR_CODES) == 21

    for cls_name in (
        "RequestContext",
        "PrepareResult",
        "PublishResult",
        "ImportResult",
        "HandoffRequest",
        "HandoffArtifact",
    ):
        u_fields = [(f.name, str(f.type)) for f in dataclasses.fields(getattr(ucm_spi, cls_name))]
        d_fields = [(f.name, str(f.type)) for f in dataclasses.fields(getattr(deep_spi, cls_name))]
        assert u_fields == d_fields, f"dataclass mismatch for {cls_name}: {u_fields} vs {d_fields}"

    expected_methods = (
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
    assert len(expected_methods) == 13
    for m in expected_methods:
        u_sig = inspect.signature(getattr(ucm_spi.DeepInferKVConnector, m))
        d_sig = inspect.signature(getattr(deep_spi.DeepInferKVConnector, m))
        assert list(u_sig.parameters.keys()) == list(d_sig.parameters.keys()), f"sig mismatch on {m}"


def test_dynamic_loader_and_spi_version_handshake(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)
    ucm_cfg = make_local_mock_config(tmp_path / "store", model_root=model_dir)

    kv_cfg = KVTransferConfig(expected_spi_version="1.0")
    conn = load_kv_connector(kv_cfg, connector_kwargs={"config": ucm_cfg})
    verify_connector_contract(conn, expected_spi_version="1.0")
    conn.close()

    # SPI version mismatch -> Fail-Closed
    bad_kv_cfg = KVTransferConfig(expected_spi_version="2.0")
    with pytest.raises(deep_spi.SpiError) as ei:
        load_kv_connector(bad_kv_cfg, connector_kwargs={"config": ucm_cfg})
    assert ei.value.code == ERR_SPI_VERSION_MISMATCH


def test_chunked_prefill_checkpoints_pop_front_and_before_prefill_preservation(tmp_path: Path) -> None:
    """Simulate DeepInfer C++ `chunk_checkpoints.pop_front()` and verify all chunk snapshots persist."""
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32)
    cfg = make_local_mock_config(tmp_path / "store", model_root=model_dir, snapshot_interval_tokens=32768)
    conn = DeepInferConnector(cfg)
    loop = NormalEngineLoop(prefix_cache=conn, cache_config=ccfg, max_num_batched_tokens=256)

    prompt = list(range(1, 641))  # 640 tokens -> 3 chunks (256, 256, 128); chunk_checkpoints [256, 512]
    out_cold = loop.submit_sync(
        NormalServingRequest(
            request_id="chunk-cold",
            prompt_token_ids=prompt,
            chunk_checkpoints=[256, 512],
            sampling_params=MockSamplingParams(max_tokens=8, temperature=0.0, seq_seed=11),
        ),
        wait_writes_on_finish=True,
    )
    assert out_cold.finish_stats is not None
    assert out_cold.finish_stats["saved_tokens"] == 640
    assert conn.stats()["leaked_buffers"] == 0

    # Verify both 256 AND 512 snapshots were persisted (before_prefill on chunk 2 did NOT discard chunk 1's snapshot!)
    ns = conn._compute_ns("tenant-a")
    posix = conn.backend.l2 if isinstance(conn.backend, TieredBackend) else conn.backend
    assert isinstance(posix, PosixBlockStore)
    chain = compute_prefix_chain(prompt[:512], namespace=ns, tenant_id="tenant-a", stride=128)
    assert posix.get_snapshot_index(namespace=ns, key=chain[1][0]) is not None  # boundary 256
    assert posix.get_snapshot_index(namespace=ns, key=chain[3][0]) is not None  # boundary 512

    # Warm request with exact 512-token prefix -> full hit R0 == L (512 == 512), after_prefill query_len == L - R == 0!
    out_full = loop.submit_sync(
        NormalServingRequest(
            request_id="full-hit",
            prompt_token_ids=prompt[:512],
            sampling_params=MockSamplingParams(max_tokens=8, temperature=0.0, seq_seed=11),
        )
    )
    assert out_full.prepare_result is not None
    assert out_full.prepare_result.restorable_tokens == 512
    assert out_full.prepare_result.resumed_tokens == 512
    after_ev = [kw for op, kw in conn.call_trace if op == "after_prefill" and kw.get("request_id") == "full-hit"]
    assert len(after_ev) == 1 and after_ev[0]["query_len"] == 0

    # Mid-prefill cancel returns all buffers cleanly (leaked_buffers == 0)
    out_cancel = loop.submit_sync(
        NormalServingRequest(
            request_id="mid-cancel",
            prompt_token_ids=[x + 9000 for x in range(1, 641)],
            chunk_checkpoints=[256, 512],
            cancel_after_chunk=1,
            sampling_params=MockSamplingParams(max_tokens=8, temperature=0.0, seq_seed=11),
        )
    )
    assert out_cancel.cancelled is True
    assert conn.stats()["leaked_buffers"] == 0
    assert conn.stats()["quarantined_tasks"] == 0
    loop.close()


def test_persist_and_load_token_thresholds(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32)
    cfg = make_local_mock_config(
        tmp_path / "store",
        model_root=model_dir,
        persist_token_threshold=384,
        load_tokens_threshold=384,
    )
    conn = DeepInferConnector(cfg)
    loop = NormalEngineLoop(prefix_cache=conn, cache_config=ccfg, max_num_batched_tokens=1024)

    # L=256 < persist_token_threshold=384 -> skip persist
    p_short = list(range(1, 257))
    out_s = loop.submit_sync(NormalServingRequest("short", p_short), wait_writes_on_finish=True)
    assert out_s.finish_stats is not None and out_s.finish_stats["saved_tokens"] == 0

    # L=384 == persist_token_threshold=384 -> DOES persist (kv_cap=384)
    p_eq = list(range(1001, 1385))
    out_eq = loop.submit_sync(NormalServingRequest("eq", p_eq), wait_writes_on_finish=True)
    assert out_eq.finish_stats is not None and out_eq.finish_stats["saved_tokens"] == 384

    # Warm read of p_eq has R_candidate=384 <= load_tokens_threshold=384 -> skip load, degraded=False!
    out_eq_warm = loop.submit_sync(NormalServingRequest("eq-warm", p_eq))
    assert out_eq_warm.prepare_result is not None
    assert out_eq_warm.prepare_result.resumed_tokens == 0
    assert out_eq_warm.prepare_result.degraded is False
    assert out_eq_warm.prepare_result.detail == "below_load_tokens_threshold"

    # L=512 > 384 -> persists boundary 512; warm read R_candidate=512 > load_tokens_threshold=384 -> LOADS!
    p_long = list(range(2001, 2513))
    loop.submit_sync(NormalServingRequest("long-cold", p_long), wait_writes_on_finish=True)
    out_long_warm = loop.submit_sync(NormalServingRequest("long-warm", p_long))
    assert out_long_warm.prepare_result is not None
    assert out_long_warm.prepare_result.resumed_tokens == 512
    assert out_long_warm.prepare_result.state_restored is True
    loop.close()


def test_prefix_cache_none_zero_regression_and_required_degrade_vs_fail_closed(tmp_path: Path) -> None:
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32)
    prompt = list(range(1, 301))

    # prefix_cache=None baseline
    loop_none = NormalEngineLoop(prefix_cache=None, cache_config=ccfg)
    out_none = loop_none.submit_sync(
        NormalServingRequest(
            "none-1", prompt, sampling_params=MockSamplingParams(max_tokens=12, temperature=0.0, seq_seed=7)
        )
    )
    assert out_none.prepare_result is None
    assert len(out_none.output_token_ids) == 12
    loop_none.close()

    # Broken store root (file instead of directory) -> required=0 degrades cleanly, required=1 Fails Closed
    bad_root = tmp_path / "not_a_dir"
    bad_root.write_text("file", encoding="utf-8")
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)

    cfg_deg = make_local_mock_config(bad_root, model_root=model_dir)
    conn_deg = DeepInferConnector(cfg_deg, required=False)
    loop_deg = NormalEngineLoop(prefix_cache=conn_deg, cache_config=ccfg)
    out_deg = loop_deg.submit_sync(
        NormalServingRequest(
            "deg-1", prompt, sampling_params=MockSamplingParams(max_tokens=12, temperature=0.0, seq_seed=7)
        )
    )
    assert out_deg.prepare_result is not None
    assert out_deg.prepare_result.degraded is True
    assert out_deg.output_token_sha256 == out_none.output_token_sha256
    loop_deg.close()

    cfg_req = make_local_mock_config(bad_root, model_root=model_dir)
    conn_req = DeepInferConnector(cfg_req, required=True)
    with pytest.raises(SpiError) as ei:
        conn_req.initialize(MockCacheEngine(ccfg), ccfg)
    assert ei.value.code == ERR_STORAGE_UNAVAILABLE


def test_state_machine_handoff_finish_fields_and_prometheus_metrics(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32)
    cfg = make_local_mock_config(tmp_path / "store", model_root=model_dir)
    conn = DeepInferConnector(cfg)
    loop = NormalEngineLoop(prefix_cache=conn, cache_config=ccfg)

    # Handoff methods MUST raise SpiError(HANDOFF_NOT_ENABLED) in Phase 1
    with pytest.raises(SpiError) as ei1:
        conn.export_handoff(
            object(),
            HandoffRequest(
                handoff_id="h1",
                attempt_id="a1",
                handoff_mode="zero_hop",
                request_id="r1",
                tenant_id="tenant-a",
            ),
        )
    assert ei1.value.code == ERR_HANDOFF_NOT_ENABLED

    with pytest.raises(SpiError) as ei2:
        conn.import_handoff(object(), object(), {"handoff_id": "h1"})
    assert ei2.value.code == ERR_HANDOFF_NOT_ENABLED

    # Illegal transition (stage_prefill without prepare/before_prefill) -> INVALID_STATE
    class FakeSeq:
        request_id = "bad-seq"
        prompt_token_ids = list(range(1, 257))
        num_cached_tokens = 0

    with pytest.raises(SpiError) as ei3:
        conn.stage_prefill(FakeSeq(), end=128)
    assert ei3.value.code == ERR_INVALID_STATE

    # Valid run -> verify finish() Appendix A.7 fields & Appendix D Prometheus export
    p = list(range(1, 301))
    out1 = loop.submit_sync(NormalServingRequest("m-cold", p), wait_writes_on_finish=True)
    out2 = loop.submit_sync(NormalServingRequest("m-warm", p))

    # Idempotent finish()
    f_again = conn.finish("m-warm")
    assert f_again == out2.finish_stats
    required_finish_keys = {
        "request_id",
        "kv_matched_tokens",
        "matched_blocks",
        "restorable_tokens",
        "resumed_tokens",
        "saved_tokens",
        "store_read_bytes",
        "store_write_bytes",
        "state_read_bytes",
        "state_write_bytes",
        "state_restored",
        "state_restored_tokens",
        "h2d_bytes",
        "d2h_bytes",
        "decode_checkpoints",
        "dropped_writes",
        "load_timeouts",
        "checksum_errors",
        "state_checksum_errors",
        "cancelled",
    }
    assert out1.finish_stats is not None
    assert required_finish_keys.issubset(out1.finish_stats.keys())

    # Stats & Prometheus export compliance (Appendix D)
    st = conn.stats()
    assert st["store_read_bytes"] >= st["state_read_bytes"]
    assert st["store_write_bytes"] >= st["state_write_bytes"]
    assert st["hit_tokens"] == st["restorable_tokens"] == st["resumed_tokens"] == 256
    assert st["hit_requests"] == 1
    assert st["state_restored_requests"] == 1

    prom = conn.render_prometheus()
    for required_metric in (
        "ucm:total_prefix_query_tokens_total",
        "ucm:total_prefix_query_blocks_total",
        "ucm:deepinfer_kv_matched_tokens_total",
        "ucm:deepinfer_restorable_tokens_total",
        "ucm:deepinfer_resumed_tokens_total",
        "ucm:deepinfer_prefix_hit_requests_total",
        "ucm:deepinfer_state_restored_requests_total",
        "ucm:deepinfer_store_read_bytes_total",
        "ucm:deepinfer_store_write_bytes_total",
        "ucm:deepinfer_h2d_bytes_total",
        "ucm:deepinfer_d2h_bytes_total",
        "ucm:deepinfer_leaked_buffers",
        "ucm:deepinfer_quarantined_tasks",
    ):
        assert required_metric in prom, f"missing Prometheus metric {required_metric}"

    # Forbidden vLLM metric names MUST NOT appear
    for forbidden in FORBIDDEN_VLLM_METRICS:
        assert forbidden not in prom, f"forbidden vLLM metric emitted: {forbidden}"

    # Close idempotency
    loop.close()
    conn.close()
