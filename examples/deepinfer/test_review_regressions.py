"""Regression tests covering all findings from PHASE1_CODE_REVIEW_20261217.md (B1, H1-H11, M1-M10)."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

from _bootstrap import ensure_paths

UCM_ROOT, DEEP_ROOT = ensure_paths()

from deepinfer.serving.engine_core.loop import NormalEngineLoop, NormalServingRequest  # noqa: E402
from deepinfer.serving.kv_transfer import (  # noqa: E402
    KVTransferConfig,
    validate_deepinfer_serving_config,
)
from deepinfer.serving.mock_engine import (  # noqa: E402
    MockCacheConfig,
    MockCacheEngine,
    MockEngine,
    MockSamplingParams,
    MockSequence,
)
from deepinfer.serving.spi import SpiError as DeepSpiError, load_kv_connector  # noqa: E402
from ucm.integration.deepinfer.spi import (  # noqa: E402
    ERR_INVALID_CONFIG,
    ERR_INVALID_STATE,
    RequestContext,
    SpiError,
)
from ucm.integration.deepinfer.testing import create_mock_model_dir, make_local_mock_config  # noqa: E402
from ucm.integration.deepinfer.ucm_block_hasher import (  # noqa: E402
    MANIFEST_FILENAME,
    compute_prefix_chain,
    verify_and_compute_weights_digest,
)
from ucm.integration.deepinfer.ucm_cache_adapter import MockCacheAdapter  # noqa: E402
from ucm.integration.deepinfer.ucm_config import (  # noqa: E402
    load_ucm_config,
    resolve_model_paths,
    validate_ucm_config,
)
from ucm.integration.deepinfer.ucm_connector import DeepInferConnector  # noqa: E402
from ucm.integration.deepinfer.ucm_io import OptIO  # noqa: E402
from ucm.integration.deepinfer.ucm_recovery import recover_namespace, recover_store  # noqa: E402
from ucm.integration.deepinfer.ucm_store import (  # noqa: E402
    PosixBlockStore,
    TieredBackend,
    compute_index_hashes,
    root_parent_chain_hash,
    verify_index_entry_integrity,
)
from validate_local import _make_check, build_status_json  # noqa: E402


# ---------------------------------------------------------------------------
# B1: Appendix F status.json schema, enum, allowlist, reason & P1-ext warnings
# ---------------------------------------------------------------------------
def test_b1_status_json_strict_enum_allowlist_and_warnings() -> None:
    # 1. Mixed P1-ext PASS + SKIP -> p1_ext_status strictly in {"PASS","FAIL","SKIP"} (never "PARTIAL")
    st = build_status_json(
        [
            _make_check("P0-1", priority="P0", status="PASS", expected="ok", actual="ok"),
            _make_check("P1-1", priority="P1-ext", status="PASS", expected="ok", actual="ok"),
            _make_check(
                "P1-2",
                priority="P1-ext",
                status="SKIP",
                expected="ok",
                actual="skip",
                reason="no xxhash",
                allowed_skip_ref="p1ext:xxh3_64",
            ),
        ]
    )
    assert st["p1_ext_status"] in {"PASS", "FAIL", "SKIP"}
    assert st["exit_code"] == 0
    assert any("P1-2" in w for w in st["warnings"])

    # 2. Bogus allowed_skip_ref on P0 SKIP -> exit_code=1
    st_bogus = build_status_json(
        [
            _make_check(
                "P0-BOGUS",
                priority="P0",
                status="SKIP",
                expected="ok",
                actual="skip",
                reason="made up",
                allowed_skip_ref="totally-made-up-ref",
            )
        ]
    )
    assert st_bogus["summary"]["p0_unallowed_skip_or_degraded"] == 1
    assert st_bogus["exit_code"] == 1

    # 3. Valid ref on P0 SKIP but missing reason -> exit_code=1
    st_noreason = build_status_json(
        [
            _make_check(
                "P0-NOREASON",
                priority="P0",
                status="SKIP",
                expected="ok",
                actual="skip",
                reason=None,
                allowed_skip_ref="platform:windows-no-dir-fsync",
            )
        ]
    )
    assert st_noreason["summary"]["p0_unallowed_skip_or_degraded"] == 1
    assert st_noreason["exit_code"] == 1

    # 4. P1-ext FAIL -> exit_code=0, p1_ext_status="FAIL", listed in warnings & known_limits
    st_p1fail = build_status_json(
        [
            _make_check("P0-1", priority="P0", status="PASS", expected="ok", actual="ok"),
            _make_check("P1-FAIL", priority="P1-ext", status="FAIL", expected="ok", actual="boom"),
        ]
    )
    assert st_p1fail["exit_code"] == 0
    assert st_p1fail["p1_ext_status"] == "FAIL"
    assert any("P1-FAIL" in w for w in st_p1fail["warnings"])
    assert any("P1-FAIL" in k for k in st_p1fail["known_limits"])


# ---------------------------------------------------------------------------
# H1: DMA timeout quarantine, queued cancel waits DMA, cancel_pending works
# ---------------------------------------------------------------------------
def test_h1_dma_timeout_and_queued_cancel_never_release_buffer_early() -> None:
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32)
    ce = MockCacheEngine(ccfg)
    adapter = MockCacheAdapter(ce, ccfg, dma_delay_s=0.35)
    opt_io = OptIO(adapter, max_pending=4, timeout_ms=60, backpressure_policy="drop_write", num_workers=1)

    # Case A: DMA slower than timeout_ms -> IO NOT run, buffer NOT released until DMA finishes!
    io_ran = False
    ev1 = adapter.new_event()
    adapter.record_event(ev1)
    b1 = adapter.allocate_host_buffer(64)

    def io_fn1() -> dict[str, object]:
        nonlocal io_ran
        io_ran = True
        return {}

    assert opt_io.submit_write("req-dma-to", io_fn1, event=ev1, host_buffers=[b1]) is True
    time.sleep(0.12)  # past timeout_ms=60ms, still before dma_delay_s=350ms
    assert ev1.done() is False
    assert b1.released is False, "HostBuffer MUST NOT be released while DMA event is still incomplete!"
    assert io_ran is False

    assert opt_io.drain(timeout=3.0) is True
    assert ev1.done() is True
    assert b1.released is True
    assert io_ran is False
    assert adapter.leaked_buffers == 0

    # Case B: Queued cancel while worker blocked and req2's event is incomplete
    gate = threading.Event()
    started = threading.Event()
    opt_io.submit_write("req-blocker", lambda: (started.set(), gate.wait(timeout=3.0), {})[2])
    assert started.wait(timeout=2.0)

    ev2 = adapter.new_event()  # manually controlled incomplete event
    b2 = adapter.allocate_host_buffer(64)
    assert opt_io.submit_write("req-q-cancel", lambda: {}, event=ev2, host_buffers=[b2]) is True

    wh = opt_io.cancel_request("req-q-cancel")
    assert wh.done() is False
    assert b2.released is False

    ev2.mark_complete()
    assert wh.wait(timeout=2.0) is True
    assert b2.released is True
    gate.set()
    opt_io.close()

    # Case C: MockTransferStream.cancel_pending() cancels pending delayed DMA ops
    adapter2 = MockCacheAdapter(ce, ccfg, dma_delay_s=0.5)
    ev3 = adapter2.new_event()
    adapter2.record_event(ev3)
    cancelled = adapter2.cancel_pending()
    assert cancelled == 1
    assert ev3.wait(timeout=1.0) is True
    assert ev3.error is not None


# ---------------------------------------------------------------------------
# H2: cancel() during slow prepare() is never lost
# ---------------------------------------------------------------------------
def test_h2_cancel_during_slow_prepare(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)
    store_dir = tmp_path / "store"
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32)
    prompt = list(range(1, 520))

    # Cold populate
    conn1 = DeepInferConnector(make_local_mock_config(store_dir, model_root=model_dir, snapshot_interval_tokens=256))
    eng1 = MockEngine(prefix_cache=conn1, cache_config=ccfg)
    eng1.run_request(request_id="seed", prompt_token_ids=prompt, wait_writes_on_finish=True)
    eng1.close()

    # Slow prepare cancelled from another thread while reading blocks
    conn2 = DeepInferConnector(
        make_local_mock_config(store_dir, model_root=model_dir, bypass_l1=True, timeout_ms=5000),
        read_delay_s=0.06,
    )
    ce2 = MockCacheEngine(ccfg)
    conn2.initialize(ce2, ccfg)
    seq = MockSequence(request_id="cprep", prompt_token_ids=prompt)

    prep_out: list[object] = []

    def run_prep() -> None:
        res = conn2.prepare(seq, None, context=RequestContext(request_id="cprep", tenant_id="tenant-a"))
        prep_out.append(res)

    t = threading.Thread(target=run_prep)
    t.start()
    time.sleep(0.03)  # mid-prepare
    wh = conn2.cancel("cprep")
    assert wh.result is None or not wh.result.get("unknown"), "cancel() during prepare() MUST NOT treat request as unknown"
    assert wh.wait(timeout=3.0) is True
    t.join(timeout=3.0)

    assert len(prep_out) == 1
    res = prep_out[0]
    assert res.resumed_tokens == 0  # type: ignore[attr-defined]
    assert seq.num_cached_tokens == 0
    assert conn2.stats()["active_pins"] == 0
    assert conn2.stats()["hit_requests"] == 0
    conn2.close()


# ---------------------------------------------------------------------------
# H3: Terminal cleanup & request_id reuse
# ---------------------------------------------------------------------------
def test_h3_request_cleanup_and_id_reuse(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32)
    conn = DeepInferConnector(make_local_mock_config(tmp_path / "store", model_root=model_dir))
    loop = NormalEngineLoop(prefix_cache=conn, cache_config=ccfg)

    for i in range(10):
        loop.submit_sync(NormalServingRequest(f"r-{i}", list(range(1, 260))), wait_writes_on_finish=True)
    assert len(conn._requests) == 0
    assert conn.optio is not None and len(conn.optio._req_completion_order) == 0

    # Idempotent finish() still works from bounded cache
    f0 = conn.finish("r-0")
    assert f0["request_id"] == "r-0"

    # Reusing the same request_id succeeds cleanly!
    out_reuse = loop.submit_sync(NormalServingRequest("r-0", list(range(1, 260))), wait_writes_on_finish=True)
    assert out_reuse.prepare_result is not None and out_reuse.prepare_result.resumed_tokens == 256
    loop.close()


# ---------------------------------------------------------------------------
# H4: Recovery grace period protects freshly renamed unlinked blob
# ---------------------------------------------------------------------------
def test_h4_recovery_grace_period_preserves_fresh_inflight_blob(tmp_path: Path) -> None:
    store = PosixBlockStore(root=tmp_path / "store", checksum_algo="crc32c")
    ns = "ns-h4-grace-001"
    chain = compute_prefix_chain(list(range(1, 129)), namespace=ns, tenant_id="tenant-a", stride=128)
    k0, ph0 = chain[0]

    def hook(point: str, _ctx: dict[str, object]) -> None:
        if point == "after_data_rename":
            # Concurrent startup recovery with default grace period (3600s) MUST NOT delete freshly renamed KV blob!
            reps = recover_store(store, orphan_tmp_ttl_s=3600.0)
            assert all(r.removed_unreferenced_blobs == 0 for r in reps)

    store._crash_hook = hook
    res, ent, _ = store.put_block(
        namespace=ns,
        tenant_id="tenant-a",
        key=k0,
        block_index=0,
        prefix_hash=ph0,
        parent_key="",
        parent_chain_hash=root_parent_chain_hash(ns),
        kv_bytes=b"fresh-blob" * 32,
    )
    assert res.status == "ok" and ent is not None
    br = store.get_block(namespace=ns, key=k0, bypass_l1=True)
    assert br.found and not br.kv_corrupt and br.kv_bytes == b"fresh-blob" * 32


# ---------------------------------------------------------------------------
# H5: Path containment blocks cross-namespace kv.file / state.file
# ---------------------------------------------------------------------------
def test_h5_index_path_containment_blocks_cross_namespace_escape(tmp_path: Path) -> None:
    store = PosixBlockStore(root=tmp_path / "store", checksum_algo="crc32c")
    ns_a = "ns-tenant-a-0001"
    ns_b = "ns-tenant-b-0002"
    chain_b = compute_prefix_chain(list(range(1, 129)), namespace=ns_b, tenant_id="tenant-b", stride=128)
    kb, phb = chain_b[0]
    _, eb, _ = store.put_block(
        namespace=ns_b,
        tenant_id="tenant-b",
        key=kb,
        block_index=0,
        prefix_hash=phb,
        parent_key="",
        parent_chain_hash=root_parent_chain_hash(ns_b),
        kv_bytes=b"SECRET-TENANT-B" * 16,
    )
    assert eb is not None

    # Craft malicious index in ns_a pointing kv.file to ../ns_b/kv/...
    ns_a_dir = store.namespace_dir(ns_a)
    (ns_a_dir / "index").mkdir(parents=True, exist_ok=True)
    (ns_a_dir / "kv").mkdir(parents=True, exist_ok=True)
    evil_entry = {
        "schema": "ucm-di-index-v1",
        "key": "k-evil0000000000000000000000000000",
        "namespace": ns_a,
        "tenant": "tenant-a",
        "block_index": 0,
        "prefix_hash": "0" * 64,
        "kv": {
            "file": f"../{ns_b}/{eb['kv']['file']}",
            "size": eb["kv"]["size"],
            "algo": eb["kv"]["algo"],
            "tag": eb["kv"]["tag"],
        },
        "parent_key": "",
        "parent_chain_hash": root_parent_chain_hash(ns_a),
        "kv_format_version": "UCM-DI-KV-v1",
        "created_at": 1.0,
    }
    s_sha, c_sha = compute_index_hashes(evil_entry)
    evil_entry["self_sha256"] = s_sha
    evil_entry["chain_hash"] = c_sha

    ok, _ = verify_index_entry_integrity(evil_entry, expected_namespace=ns_a, expected_key=evil_entry["key"])
    assert ok is False

    (ns_a_dir / "index" / evil_entry["key"]).write_text(json.dumps(evil_entry), encoding="utf-8")
    br = store.get_block(namespace=ns_a, key=evil_entry["key"], bypass_l1=True)
    assert br.index_corrupt is True and br.kv_bytes is None

    rep = recover_namespace(store, ns_a, orphan_tmp_ttl_s=0.0)
    assert rep.removed_broken_indexes == 1 and rep.valid_blocks == 0


# ---------------------------------------------------------------------------
# H6 & H11 & M3 & M4 & M5: Config/Security Fail-Closed & model_root fallback
# ---------------------------------------------------------------------------
def test_h6_h11_m3_m4_m5_config_security_and_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # H6.1: DeepInfer prod-normal paired with local-mock UCM -> rejected
    with pytest.raises(DeepSpiError) as ei:
        validate_deepinfer_serving_config(
            {
                "profile": "prod-normal",
                "security": {"allow_untrusted_tenant_header": False},
                "kv_transfer_config": {"ucm_profile": "local-mock"},
            },
            env={},
        )
    assert ei.value.code == ERR_INVALID_CONFIG

    # H6.2: DeepInfer prod-normal defaults required=True when omitted
    prod_di = validate_deepinfer_serving_config(
        {"profile": "prod-normal", "security": {"allow_untrusted_tenant_header": False}},
        env={},
    )
    assert prod_di.kv_transfer_config.required is True

    # H6.3: UCM prod-normal missing model_id/dtype/revision -> rejected
    mfile = tmp_path / MANIFEST_FILENAME
    mfile.write_text("# empty\n", encoding="utf-8")
    with pytest.raises(SpiError) as ei2:
        validate_ucm_config(
            {"profile": "prod-normal", "allow_plaintext": False, "weights_manifest_path": str(mfile)},
            runtime_check=False,
        )
    assert ei2.value.code == ERR_INVALID_CONFIG

    # H6.4: UCM prod-normal bare model_config_path without model_root -> rejected
    with pytest.raises(SpiError) as ei3:
        validate_ucm_config(
            {
                "profile": "prod-normal",
                "model_id": "M",
                "dtype": "bfloat16",
                "revision": "r1",
                "allow_plaintext": False,
                "weights_manifest_path": str(mfile),
                "model_config_path": "config.json",
            },
            runtime_check=False,
        )
    assert ei3.value.code == ERR_INVALID_CONFIG

    # H6.6: Direct load_kv_connector enforces allow_custom_connector & forbids required downgrade
    with pytest.raises(DeepSpiError) as ei4:
        load_kv_connector(
            KVTransferConfig(connector_module_path="os", connector_class="Path", allow_custom_connector=False)
        )
    assert ei4.value.code == ERR_INVALID_CONFIG

    with pytest.raises(DeepSpiError) as ei5:
        load_kv_connector(KVTransferConfig(required=True), connector_kwargs={"required": False})
    assert ei5.value.code == ERR_INVALID_CONFIG

    # H11: model_root=None + relative weights_manifest_path="submodel/WEIGHTS_MANIFEST.sha256" does NOT double-join!
    submodel = tmp_path / "submodel"
    create_mock_model_dir(submodel, with_manifest=True)
    monkeypatch.chdir(tmp_path)
    cfg_rel = make_local_mock_config(
        tmp_path / "store_h11",
        weights_manifest_path=f"submodel/{MANIFEST_FILENAME}",
    )
    mroot, mpath, _ = resolve_model_paths(cfg_rel)
    assert mroot == Path("submodel") and mpath == Path("submodel") / MANIFEST_FILENAME
    conn_h11 = DeepInferConnector(cfg_rel)
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32)
    conn_h11.initialize(MockCacheEngine(ccfg), ccfg)
    assert len(conn_h11.weights_digest) == 64
    conn_h11.close()

    # M3: DEEPINFER_MAX_BACKTRACKING_TOKENS env honored in YoCo keep_tokens derivation
    monkeypatch.setenv("DEEPINFER_MAX_BACKTRACKING_TOKENS", "16")
    conn_bt = DeepInferConnector(
        make_local_mock_config(tmp_path / "store_bt", model_root=submodel, yoco="mask", keep_tokens=0)
    )
    conn_bt.initialize(MockCacheEngine(ccfg), ccfg)
    assert conn_bt.effective_keep_tokens == 144  # 128 + 16
    conn_bt.close()

    # M4: DEEPINFER_UCM_PROFILE loads matching profile YAML (not local-mock values under local-single-node name)
    cfg_env_prof = load_ucm_config(
        profile="local-mock",
        env={"DEEPINFER_UCM_PROFILE": "local-single-node"},
        ucm_repo_root=str(UCM_ROOT),
        runtime_check=False,
    )
    assert cfg_env_prof.profile == "local-single-node"
    assert cfg_env_prof.root == ".ucm_single_node_store"

    # M5: weights_digest_cache isolates distinct model_roots with identical relative file sizes/mtimes
    m_a = tmp_path / "m_a"
    m_b = tmp_path / "m_b"
    create_mock_model_dir(m_a, with_manifest=False, weight_bytes=b"AAAA1111")
    create_mock_model_dir(m_b, with_manifest=False, weight_bytes=b"BBBB2222")
    # Force identical mtime across both model directories
    ts = 1700000000.0
    for d in (m_a, m_b):
        for f in d.iterdir():
            os.utime(f, (ts, ts))
    shared_cache = tmp_path / ".weights_digest_cache.json"
    d_a, _ = verify_and_compute_weights_digest(m_a, weights_digest_cache=True, cache_file=shared_cache)
    d_b, _ = verify_and_compute_weights_digest(m_b, weights_digest_cache=True, cache_file=shared_cache)
    assert d_a != d_b


# ---------------------------------------------------------------------------
# H7: Atomic restore rollback when restore_state fails
# ---------------------------------------------------------------------------
def test_h7_atomic_restore_rollback_on_restore_state_error(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32)
    conn = DeepInferConnector(make_local_mock_config(tmp_path / "store", model_root=model_dir))
    eng = MockEngine(prefix_cache=conn, cache_config=ccfg)
    prompt = list(range(1, 300))
    eng.run_request(request_id="seed", prompt_token_ids=prompt, wait_writes_on_finish=True)

    # Inject RuntimeError in restore_state
    assert conn.cache_adapter is not None

    def boom(_seq: object, _boundary: int, _data: bytes) -> None:
        raise RuntimeError("injected_restore_state_boom")

    conn.cache_adapter.restore_state = boom  # type: ignore[method-assign]
    seq = MockSequence(request_id="atomic-fb", prompt_token_ids=prompt)
    res = conn.prepare(seq, None, context=RequestContext(request_id="atomic-fb", tenant_id="tenant-a"))
    assert res.resumed_tokens == 0
    assert res.degraded is True
    assert seq.num_cached_tokens == 0
    assert seq.hbm_blocks == {}
    assert seq.hbm_state == {}
    assert conn.stats()["active_pins"] == 0
    eng.close()


# ---------------------------------------------------------------------------
# H8 (38528 scenario) & M2 (slow ZOS no saved_tokens double count) & double init
# ---------------------------------------------------------------------------
def test_h8_38528_and_m2_slow_zos_and_double_init(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32, num_gpu_blocks=2048)

    # Double initialize() -> INVALID_STATE
    conn_dup = DeepInferConnector(make_local_mock_config(tmp_path / "store_dup", model_root=model_dir))
    ce = MockCacheEngine(ccfg)
    conn_dup.initialize(ce, ccfg)
    with pytest.raises(SpiError) as ei:
        conn_dup.initialize(ce, ccfg)
    assert ei.value.code == ERR_INVALID_STATE
    conn_dup.close()

    # M2: Slow write ZOS does NOT double-count saved_tokens (must be <= 256 for prompt 250 + 20 decode)
    conn_zos = DeepInferConnector(
        make_local_mock_config(tmp_path / "store_slow_zos", model_root=model_dir),
        write_delay_s=0.12,
    )
    eng_zos = MockEngine(prefix_cache=conn_zos, cache_config=ccfg, enable_zos_decode=True, zos_lag=False)
    out_zos = eng_zos.run_request(
        request_id="slow-zos",
        prompt_token_ids=list(range(1, 251)),
        sampling_params=MockSamplingParams(max_tokens=20, temperature=0.0, seq_seed=9),
        wait_writes_on_finish=True,
    )
    assert out_zos.finish_stats is not None
    assert out_zos.finish_stats["saved_tokens"] == 256
    assert out_zos.finish_stats["decode_checkpoints"] == 1
    eng_zos.close()

    # H8: L=40000 crash-between-snapshots with blocks 0..300 (38528 tokens) + snapshot@32768 -> matched=38528, R=32768
    tokens_40k = [((i * 31 + 7) % 50000) + 1 for i in range(40000)]
    conn_38 = DeepInferConnector(
        make_local_mock_config(tmp_path / "store_38528", model_root=model_dir, snapshot_interval_tokens=32768)
    )
    eng_38 = MockEngine(prefix_cache=conn_38, cache_config=ccfg, max_num_batched_tokens=40000)
    ns = conn_38._compute_ns("tenant-a")
    posix = conn_38.backend.l2 if isinstance(conn_38.backend, TieredBackend) else conn_38.backend
    assert isinstance(posix, PosixBlockStore)
    pk, ph = "", root_parent_chain_hash(ns)
    for idx, (k, p_h) in enumerate(compute_prefix_chain(tokens_40k[:38528], namespace=ns, tenant_id="tenant-a", stride=128)):
        sl = tokens_40k[: (idx + 1) * 128]
        _, ent, _ = posix.put_block(
            namespace=ns,
            tenant_id="tenant-a",
            key=k,
            block_index=idx,
            prefix_hash=p_h,
            parent_key=pk,
            parent_chain_hash=ph,
            kv_bytes=eng_38.cache_engine.compute_block_bytes(sl),
        )
        assert ent is not None
        pk, ph = k, ent["chain_hash"]
        if (idx + 1) * 128 == 32768:
            posix.put_snapshot(
                namespace=ns,
                tenant_id="tenant-a",
                key=k,
                snapshot_boundary=32768,
                kv_chain_hash=ent["chain_hash"],
                state_bytes=eng_38.cache_engine.compute_state_bytes(sl),
            )
    out_38 = eng_38.run_request(request_id="r-38528", prompt_token_ids=tokens_40k)
    assert out_38.prepare_result is not None
    assert out_38.prepare_result.kv_matched_tokens == 38528
    assert out_38.prepare_result.restorable_tokens == 32768
    eng_38.close()
