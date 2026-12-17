"""Checksums, decoupled PosixBlockStore, L=40000 matrix, recovery, L1/L2 tiering & import isolation tests (U-P1-00..07)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from _bootstrap import ensure_paths

UCM_ROOT, DEEP_ROOT = ensure_paths()

from deepinfer.serving.mock_engine import MockCacheConfig, MockEngine  # noqa: E402
from ucm.integration.deepinfer.spi import ERR_CHECKSUM_ALGO_UNSUPPORTED, SpiError  # noqa: E402
from ucm.integration.deepinfer.testing import create_mock_model_dir, make_local_mock_config  # noqa: E402
from ucm.integration.deepinfer.ucm_block_hasher import compute_prefix_chain  # noqa: E402
from ucm.integration.deepinfer.ucm_checksum import compute_checksum, crc32c, verify_checksum  # noqa: E402
from ucm.integration.deepinfer.ucm_connector import DeepInferConnector  # noqa: E402
from ucm.integration.deepinfer.ucm_recovery import recover_namespace  # noqa: E402
from ucm.integration.deepinfer.ucm_store import (  # noqa: E402
    PosixBlockStore,
    TieredBackend,
    root_parent_chain_hash,
)


def test_import_isolation_clean_subprocesses() -> None:
    """Verify both `ucm` and `deepinfer` import cleanly on this host without native .so / POSIX-only crashes."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(UCM_ROOT), str(DEEP_ROOT)])
    code = (
        "import ucm; import ucm.integration.deepinfer; "
        "import deepinfer; import deepinfer.serving; "
        "assert hasattr(ucm, '__file__') and hasattr(deepinfer, '__file__'); print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f"stderr={proc.stderr} stdout={proc.stdout}"
    assert "OK" in proc.stdout


def test_checksum_algorithms_and_rfc3720_vector() -> None:
    # RFC 3720 CRC32C known test vector: b"123456789" -> 0xE3069283
    assert crc32c(b"123456789") == 0xE3069283
    tag_c = compute_checksum(b"123456789", "crc32c")
    assert tag_c == "crc32c:e3069283"
    assert verify_checksum(b"123456789", "crc32c", tag_c)
    assert not verify_checksum(b"123456780", "crc32c", tag_c)

    tag_s = compute_checksum(b"hello", "sha256")
    assert tag_s.startswith("sha256:") and len(tag_s) == len("sha256:") + 64
    assert verify_checksum(b"hello", "sha256", tag_s)

    tag_n = compute_checksum(b"hello", "none")
    assert tag_n == ""
    assert verify_checksum(b"hello", "none", "")

    try:
        import xxhash  # type: ignore[import-not-found]  # noqa: F401
        has_xxhash = True
    except ImportError:
        has_xxhash = False
    if not has_xxhash:
        with pytest.raises(SpiError) as ei:
            compute_checksum(b"abc", "xxh3_64")
        assert ei.value.code == ERR_CHECKSUM_ALGO_UNSUPPORTED


def test_decoupled_index_and_snapshot_upgrade_without_breaking_chain(tmp_path: Path) -> None:
    store = PosixBlockStore(root=tmp_path / "store", checksum_algo="crc32c")
    ns = "ns-decoupled-001"
    chain = compute_prefix_chain(list(range(1, 385)), namespace=ns, tenant_id="tenant-a", stride=128)
    (k0, ph0), (k1, ph1), (k2, ph2) = chain

    # Write 3 KV-only blocks (no snapshots yet)
    res0, e0, _ = store.put_block(
        namespace=ns,
        tenant_id="tenant-a",
        key=k0,
        block_index=0,
        prefix_hash=ph0,
        parent_key="",
        parent_chain_hash=root_parent_chain_hash(ns),
        kv_bytes=b"kv0" * 64,
    )
    assert res0.status == "ok" and e0 is not None
    res1, e1, _ = store.put_block(
        namespace=ns,
        tenant_id="tenant-a",
        key=k1,
        block_index=1,
        prefix_hash=ph1,
        parent_key=k0,
        parent_chain_hash=e0["chain_hash"],
        kv_bytes=b"kv1" * 64,
    )
    assert res1.status == "ok" and e1 is not None
    res2, e2, _ = store.put_block(
        namespace=ns,
        tenant_id="tenant-a",
        key=k2,
        block_index=2,
        prefix_hash=ph2,
        parent_key=k1,
        parent_chain_hash=e1["chain_hash"],
        kv_bytes=b"kv2" * 64,
    )
    assert res2.status == "ok" and e2 is not None

    # Verify index JSON has NO embedded state/snapshot_boundary and NO mandatory sha256 on kv blob
    idx1 = json.loads((store.namespace_dir(ns) / "index" / k1).read_text(encoding="utf-8"))
    assert idx1["schema"] == "ucm-di-index-v1"
    assert "state" not in idx1
    assert "snapshot_boundary" not in idx1
    assert "sha256" not in idx1["kv"]
    assert idx1["kv"]["tag"].startswith("crc32c:")

    # Attach snapshot to k1 AFTER k2 already points to k1.chain_hash
    sres, sentry, _ = store.put_snapshot(
        namespace=ns,
        tenant_id="tenant-a",
        key=k1,
        snapshot_boundary=256,
        kv_chain_hash=e1["chain_hash"],
        state_bytes=b"state-256" * 16,
    )
    assert sres.status == "ok" and sentry is not None

    snap1 = json.loads((store.namespace_dir(ns) / "snapshots" / k1).read_text(encoding="utf-8"))
    assert snap1["schema"] == "ucm-di-snapshot-v1"
    assert snap1["kv_chain_hash"] == e1["chain_hash"]
    assert "sha256" not in snap1["state"]

    # k2's parent chain MUST STILL validate cleanly because index/<k1> was untouched!
    b2 = store.get_block(namespace=ns, key=k2, bypass_l1=True, read_kv=True)
    assert b2.found and not b2.kv_corrupt and not b2.index_corrupt
    assert b2.index is not None and b2.index["parent_chain_hash"] == e1["chain_hash"]
    assert b2.kv_bytes == b"kv2" * 64

    # Corrupt State@256 blob -> quarantine snapshot ONLY; KV blocks 0..2 MUST remain completely intact!
    st_path = store.namespace_dir(ns) / snap1["state"]["file"]
    st_data = bytearray(st_path.read_bytes())
    st_data[0] ^= 0xFF
    st_path.write_bytes(bytes(st_data))

    sr = store.get_snapshot(namespace=ns, key=k1, expected_kv_chain_hash=e1["chain_hash"], bypass_l1=True)
    assert sr.state_corrupt
    store.quarantine_snapshot(namespace=ns, key=k1, reason="corrupt_state")
    assert not (store.namespace_dir(ns) / "snapshots" / k1).exists()
    assert store.get_block(namespace=ns, key=k1, bypass_l1=True).found
    assert store.get_block(namespace=ns, key=k2, bypass_l1=True).found


def test_l40000_restorability_matrix_end_to_end(tmp_path: Path) -> None:
    """Validate Appendix B.3 L=40000 matrix across 6 scenarios."""
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)
    tokens_40k = [((i * 31 + 7) % 50000) + 1 for i in range(40000)]

    def make_conn(store_dir: Path, **cfg_over: object) -> tuple[DeepInferConnector, MockEngine, PosixBlockStore]:
        cfg = make_local_mock_config(
            store_dir,
            model_root=model_dir,
            snapshot_interval_tokens=32768,
            **cfg_over,
        )
        conn = DeepInferConnector(cfg)
        ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32, num_gpu_blocks=2048)
        # MockEngine.__init__ calls conn.initialize(cache_engine, cache_config)
        eng = MockEngine(prefix_cache=conn, cache_config=ccfg, max_num_batched_tokens=40000)
        backend = conn.backend
        posix = backend.l2 if isinstance(backend, TieredBackend) else backend
        assert isinstance(posix, PosixBlockStore)
        return conn, eng, posix

    # 1. Normal L=40000, keep=0 -> snapshots at 32768 and 39936; warm read hits R=39936
    s1 = tmp_path / "s1"
    conn, eng, posix1 = make_conn(s1)
    eng.run_request(request_id="cold", prompt_token_ids=tokens_40k, wait_writes_on_finish=True)
    out_warm = eng.run_request(request_id="warm", prompt_token_ids=tokens_40k)
    assert out_warm.prepare_result is not None
    assert out_warm.prepare_result.kv_matched_tokens == 39936
    assert out_warm.prepare_result.restorable_tokens == 39936
    assert out_warm.prepare_result.resumed_tokens == 39936
    assert out_warm.prepare_result.state_restored is True

    # 2. Corrupt State@39936 -> fallback to earlier snapshot R=32768 (kv_matched=39936 > R=32768)
    ns = conn._compute_ns("tenant-a")
    chain = compute_prefix_chain(tokens_40k[:39936], namespace=ns, tenant_id="tenant-a", stride=128)
    k_39936 = chain[-1][0]
    snap_path = posix1.namespace_dir(ns) / "snapshots" / k_39936
    snap_json = json.loads(snap_path.read_text(encoding="utf-8"))
    st_file = posix1.namespace_dir(ns) / snap_json["state"]["file"]
    st_raw = bytearray(st_file.read_bytes())
    st_raw[0] ^= 0x55
    st_file.write_bytes(bytes(st_raw))
    conn.clear_l1()

    out_fb = eng.run_request(request_id="bad_state_39936", prompt_token_ids=tokens_40k)
    assert out_fb.prepare_result is not None
    assert out_fb.prepare_result.kv_matched_tokens == 39936
    assert out_fb.prepare_result.restorable_tokens == 32768
    assert out_fb.prepare_result.resumed_tokens == 32768
    assert out_fb.prepare_result.state_restored is True
    assert out_fb.prepare_result.degraded is True
    assert conn.stats()["state_checksum_errors"] >= 1
    conn.close()

    # 3. Crash-between-snapshots: blocks 0..299 (38400 tokens) + snapshot@32768 ONLY -> matched=38400, R=32768
    s3 = tmp_path / "s3"
    conn3, eng3, posix3 = make_conn(s3)
    ns3 = conn3._compute_ns("tenant-a")
    chain3 = compute_prefix_chain(tokens_40k[:38400], namespace=ns3, tenant_id="tenant-a", stride=128)
    p_key, p_hash = "", root_parent_chain_hash(ns3)
    for idx, (k, ph) in enumerate(chain3):
        prefix_slice = tokens_40k[: (idx + 1) * 128]
        _, ent, _ = posix3.put_block(
            namespace=ns3,
            tenant_id="tenant-a",
            key=k,
            block_index=idx,
            prefix_hash=ph,
            parent_key=p_key,
            parent_chain_hash=p_hash,
            kv_bytes=eng3.cache_engine.compute_block_bytes(prefix_slice),
        )
        assert ent is not None
        p_key, p_hash = k, ent["chain_hash"]
        if (idx + 1) * 128 == 32768:
            posix3.put_snapshot(
                namespace=ns3,
                tenant_id="tenant-a",
                key=k,
                snapshot_boundary=32768,
                kv_chain_hash=ent["chain_hash"],
                state_bytes=eng3.cache_engine.compute_state_bytes(prefix_slice),
            )
    out3 = eng3.run_request(request_id="crash_mid", prompt_token_ids=tokens_40k)
    assert out3.prepare_result is not None
    assert out3.prepare_result.kv_matched_tokens == 38400
    assert out3.prepare_result.restorable_tokens == 32768
    assert out3.prepare_result.degraded is True
    conn3.close()

    # 4. Blocks 0..254 (32640 tokens, no snapshot) -> kv_matched=32640, R=0
    s4 = tmp_path / "s4"
    conn4, eng4, posix4 = make_conn(s4)
    ns4 = conn4._compute_ns("tenant-a")
    p_key, p_hash = "", root_parent_chain_hash(ns4)
    for idx, (k, ph) in enumerate(compute_prefix_chain(tokens_40k[:32640], namespace=ns4, tenant_id="tenant-a", stride=128)):
        _, ent, _ = posix4.put_block(
            namespace=ns4,
            tenant_id="tenant-a",
            key=k,
            block_index=idx,
            prefix_hash=ph,
            parent_key=p_key,
            parent_chain_hash=p_hash,
            kv_bytes=eng4.cache_engine.compute_block_bytes(tokens_40k[: (idx + 1) * 128]),
        )
        assert ent is not None
        p_key, p_hash = k, ent["chain_hash"]
    out4 = eng4.run_request(request_id="no_snap_254", prompt_token_ids=tokens_40k)
    assert out4.prepare_result is not None
    assert out4.prepare_result.kv_matched_tokens == 32640
    assert out4.prepare_result.restorable_tokens == 0
    assert out4.prepare_result.state_restored is False
    conn4.close()

    # 5. Blocks 0..255 (32768 tokens, KV-only, no snapshot) -> kv_matched=32768, R=0
    s5 = tmp_path / "s5"
    conn5, eng5, posix5 = make_conn(s5)
    ns5 = conn5._compute_ns("tenant-a")
    p_key, p_hash = "", root_parent_chain_hash(ns5)
    for idx, (k, ph) in enumerate(compute_prefix_chain(tokens_40k[:32768], namespace=ns5, tenant_id="tenant-a", stride=128)):
        _, ent, _ = posix5.put_block(
            namespace=ns5,
            tenant_id="tenant-a",
            key=k,
            block_index=idx,
            prefix_hash=ph,
            parent_key=p_key,
            parent_chain_hash=p_hash,
            kv_bytes=eng5.cache_engine.compute_block_bytes(tokens_40k[: (idx + 1) * 128]),
        )
        assert ent is not None
        p_key, p_hash = k, ent["chain_hash"]
    out5 = eng5.run_request(request_id="no_snap_255", prompt_token_ids=tokens_40k)
    assert out5.prepare_result is not None
    assert out5.prepare_result.kv_matched_tokens == 32768
    assert out5.prepare_result.restorable_tokens == 0
    conn5.close()

    # 6. YoCo keep_tokens=140 -> L=40000 cap=39808 -> R=39808
    s6 = tmp_path / "s6"
    conn6, eng6, _ = make_conn(s6, yoco="mask", keep_tokens=140)
    eng6.run_request(request_id="yoco_cold", prompt_token_ids=tokens_40k, wait_writes_on_finish=True)
    out6 = eng6.run_request(request_id="yoco_warm", prompt_token_ids=tokens_40k)
    assert out6.prepare_result is not None
    assert out6.prepare_result.restorable_tokens == 39808
    assert out6.prepare_result.resumed_tokens == 39808
    conn6.close()


def test_recovery_cleans_orphans_broken_indexes_dangling_snapshots_and_preserves_valid(tmp_path: Path) -> None:
    store = PosixBlockStore(root=tmp_path / "rec_store", checksum_algo="crc32c")
    ns = "ns-recovery-001"
    chain = compute_prefix_chain(list(range(1, 385)), namespace=ns, tenant_id="tenant-a", stride=128)
    (k0, ph0), (k1, ph1), (k2, ph2) = chain

    _, e0, _ = store.put_block(
        namespace=ns,
        tenant_id="tenant-a",
        key=k0,
        block_index=0,
        prefix_hash=ph0,
        parent_key="",
        parent_chain_hash=root_parent_chain_hash(ns),
        kv_bytes=b"valid0" * 32,
    )
    assert e0 is not None
    store.put_snapshot(
        namespace=ns,
        tenant_id="tenant-a",
        key=k0,
        snapshot_boundary=128,
        kv_chain_hash=e0["chain_hash"],
        state_bytes=b"state0" * 16,
    )
    _, e1, _ = store.put_block(
        namespace=ns,
        tenant_id="tenant-a",
        key=k1,
        block_index=1,
        prefix_hash=ph1,
        parent_key=k0,
        parent_chain_hash=e0["chain_hash"],
        kv_bytes=b"valid1" * 32,
    )
    assert e1 is not None
    _, e2, _ = store.put_block(
        namespace=ns,
        tenant_id="tenant-a",
        key=k2,
        block_index=2,
        prefix_hash=ph2,
        parent_key=k1,
        parent_chain_hash=e1["chain_hash"],
        kv_bytes=b"corrupt2" * 32,
    )
    assert e2 is not None
    store.put_snapshot(
        namespace=ns,
        tenant_id="tenant-a",
        key=k2,
        snapshot_boundary=384,
        kv_chain_hash=e2["chain_hash"],
        state_bytes=b"state2" * 16,
    )

    ns_dir = store.namespace_dir(ns)
    idx2 = json.loads((ns_dir / "index" / k2).read_text(encoding="utf-8"))
    (ns_dir / idx2["kv"]["file"]).write_bytes(b"X" * 10)
    (ns_dir / "tmp" / "orphan.tmp").write_bytes(b"tmp")
    (ns_dir / "kv" / "unreferenced.bin").write_bytes(b"garbage")
    (ns_dir / "state" / "unreferenced.bin").write_bytes(b"garbage")
    (ns_dir / "snapshots" / "k-dangling").write_text("{}", encoding="utf-8")

    rep = recover_namespace(store, ns, orphan_tmp_ttl_s=0.0)
    assert rep.removed_tmp_files == 1
    assert rep.removed_broken_indexes == 1
    assert rep.removed_broken_snapshots == 2  # k2's snapshot + k-dangling
    assert rep.removed_unreferenced_blobs >= 2
    assert rep.valid_blocks == 2  # k0 (snapshot) + k1 (KV-only tail) preserved!
    assert rep.valid_snapshots == 1  # k0 snapshot preserved!
    assert store.get_block(namespace=ns, key=k0, bypass_l1=True).found
    assert store.get_block(namespace=ns, key=k1, bypass_l1=True).found
    assert store.get_snapshot(namespace=ns, key=k0, expected_kv_chain_hash=e0["chain_hash"], bypass_l1=True).found


def test_split_slot_l1_l2_tiering_lru_and_bypass_l1(tmp_path: Path) -> None:
    l2 = PosixBlockStore(root=tmp_path / "l2", checksum_algo="crc32c")
    tiered = TieredBackend(l2=l2, l1_capacity_bytes=1024)
    ns = "ns-tiered-001"
    chain = compute_prefix_chain(list(range(1, 385)), namespace=ns, tenant_id="tenant-a", stride=128)
    (k0, ph0), (k1, ph1), (k2, ph2) = chain

    # Put KV-only k0 -> cached in L1 (ns, k0, "kv")
    _, e0, _ = tiered.put_block(
        namespace=ns,
        tenant_id="tenant-a",
        key=k0,
        block_index=0,
        prefix_hash=ph0,
        parent_key="",
        parent_chain_hash=root_parent_chain_hash(ns),
        kv_bytes=b"K" * 400,
    )
    assert e0 is not None
    b0_l1 = tiered.get_block(namespace=ns, key=k0, bypass_l1=False)
    assert b0_l1.found and b0_l1.tier == "l1" and b0_l1.l2_kv_read_bytes == 0

    # Upgrade k0 with snapshot -> L1 state slot becomes immediately visible without KV miss!
    tiered.put_snapshot(
        namespace=ns,
        tenant_id="tenant-a",
        key=k0,
        snapshot_boundary=128,
        kv_chain_hash=e0["chain_hash"],
        state_bytes=b"S" * 200,
    )
    s0_l1 = tiered.get_snapshot(namespace=ns, key=k0, expected_kv_chain_hash=e0["chain_hash"], bypass_l1=False)
    assert s0_l1.found and s0_l1.tier == "l1" and s0_l1.l2_state_read_bytes == 0

    # Quarantine snapshot only -> L1 state slot evicted, L1 KV slot STILL HIT!
    tiered.quarantine_snapshot(namespace=ns, key=k0, reason="test")
    assert not tiered.get_snapshot(namespace=ns, key=k0, expected_kv_chain_hash=e0["chain_hash"]).found
    b0_still_l1 = tiered.get_block(namespace=ns, key=k0)
    assert b0_still_l1.found and b0_still_l1.tier == "l1"

    # Push k1 and k2 (400B each -> total 1200B > 1024B) -> LRU evicts k0 from L1, k0 still readable from L2!
    _, e1, _ = tiered.put_block(
        namespace=ns,
        tenant_id="tenant-a",
        key=k1,
        block_index=1,
        prefix_hash=ph1,
        parent_key=k0,
        parent_chain_hash=e0["chain_hash"],
        kv_bytes=b"M" * 400,
    )
    assert e1 is not None
    tiered.put_block(
        namespace=ns,
        tenant_id="tenant-a",
        key=k2,
        block_index=2,
        prefix_hash=ph2,
        parent_key=k1,
        parent_chain_hash=e1["chain_hash"],
        kv_bytes=b"N" * 400,
    )
    assert tiered.l1.evictions >= 1
    assert tiered.l1.used_bytes <= 1024

    # bypass_l1=True reads directly from L2 without polluting fresh L1
    tiered_bypass = TieredBackend(l2=l2, l1_capacity_bytes=4096)
    b0_l2 = tiered_bypass.get_block(namespace=ns, key=k0, bypass_l1=True)
    assert b0_l2.found and b0_l2.tier == "l2" and b0_l2.l2_kv_read_bytes == 400
    assert tiered_bypass.l1.used_bytes == 0
