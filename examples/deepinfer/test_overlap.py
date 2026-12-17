"""OptIO async queue, backpressure, cancel->WaitHandle ordering, read-during-write & ZOS mock tests (U-P1-09..10)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from _bootstrap import ensure_paths

ensure_paths()

from deepinfer.serving.mock_engine import (  # noqa: E402
    MockCacheConfig,
    MockCacheEngine,
    MockEngine,
    MockSamplingParams,
    MockSequence,
)
from ucm.integration.deepinfer.testing import create_mock_model_dir, make_local_mock_config  # noqa: E402
from ucm.integration.deepinfer.ucm_block_hasher import compute_prefix_chain  # noqa: E402
from ucm.integration.deepinfer.ucm_cache_adapter import MockCacheAdapter  # noqa: E402
from ucm.integration.deepinfer.ucm_connector import DeepInferConnector  # noqa: E402
from ucm.integration.deepinfer.ucm_io import OptIO  # noqa: E402
from ucm.integration.deepinfer.ucm_store import PosixBlockStore, root_parent_chain_hash  # noqa: E402


def _make_adapter() -> tuple[MockCacheConfig, MockCacheEngine, MockCacheAdapter]:
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32)
    ce = MockCacheEngine(ccfg)
    adapter = MockCacheAdapter(ce, ccfg)
    return ccfg, ce, adapter


def test_optio_drop_write_backpressure_and_drain() -> None:
    _, _, adapter = _make_adapter()
    gate = threading.Event()
    started = threading.Event()
    executed: list[str] = []

    opt_io = OptIO(adapter, max_pending=1, backpressure_policy="drop_write", num_workers=1)

    b1 = adapter.allocate_host_buffer(64)
    ok1 = opt_io.submit_write(
        "req-bp",
        lambda: (started.set(), gate.wait(timeout=5.0), executed.append("t1")) and {},
        host_buffers=[b1],
    )
    assert ok1 is True
    assert started.wait(timeout=2.0)

    # Queue has max_pending=1 and t1 is inflight (counts toward pending_writes == max_pending) -> t2 dropped immediately!
    t0 = time.monotonic()
    b2 = adapter.allocate_host_buffer(64)
    ok2 = opt_io.submit_write(
        "req-bp",
        lambda: (executed.append("t2"), {})[1],
        host_buffers=[b2],
    )
    elapsed = time.monotonic() - t0
    assert ok2 is False
    assert elapsed < 0.2
    assert opt_io.backpressure_drops >= 1
    assert b2.released is True

    gate.set()
    assert opt_io.drain(timeout=5.0)
    assert opt_io.pending_writes == 0
    assert adapter.leaked_buffers == 0
    opt_io.close()


def test_optio_cancel_wait_handle_strict_release_order() -> None:
    """Verify strict ordering: dma_done -> io_done -> buffer_released -> pin_released."""
    _, _, adapter = _make_adapter()
    io_started = threading.Event()
    io_release = threading.Event()

    ev = adapter.new_event()
    buf = adapter.allocate_host_buffer(128)
    opt_io = OptIO(adapter, max_pending=4, backpressure_policy="drop_write", num_workers=1)

    def io_fn() -> dict[str, object]:
        io_started.set()
        io_release.wait(timeout=5.0)
        return {"ok": True}

    assert opt_io.submit_write("req-cancel", io_fn, event=ev, host_buffers=[buf]) is True
    # Complete DMA event so worker enters io_fn
    ev.mark_complete()
    assert io_started.wait(timeout=2.0)

    pin_released = False

    def release_pins() -> None:
        nonlocal pin_released
        pin_released = True

    wh = opt_io.cancel_request("req-cancel", release_pins_cb=release_pins)
    assert opt_io.quarantined_tasks >= 1

    io_release.set()
    assert wh.wait(timeout=5.0)
    assert pin_released is True
    order = opt_io.get_completion_order("req-cancel")
    assert order == ["dma_done", "io_done", "buffer_released", "pin_released"]
    assert opt_io.quarantined_tasks == 0
    assert opt_io.pending_writes == 0
    assert adapter.leaked_buffers == 0
    opt_io.close()


def test_read_during_write_visibility_and_cancel_preserves_committed(tmp_path: Path) -> None:
    """Before atomic link: reader misses; after atomic link: reader hits; cancel never deletes committed data."""
    _, _, adapter = _make_adapter()
    store = PosixBlockStore(root=tmp_path / "rw_store", checksum_algo="crc32c")
    ns = "ns-rw-001"
    chain = compute_prefix_chain(list(range(1, 257)), namespace=ns, tenant_id="tenant-a", stride=128)
    (k0, ph0), (k1, ph1) = chain

    _, e0, _ = store.put_block(
        namespace=ns,
        tenant_id="tenant-a",
        key=k0,
        block_index=0,
        prefix_hash=ph0,
        parent_key="",
        parent_chain_hash=root_parent_chain_hash(ns),
        kv_bytes=b"kv0" * 64,
    )
    assert e0 is not None
    store.put_snapshot(
        namespace=ns,
        tenant_id="tenant-a",
        key=k0,
        snapshot_boundary=128,
        kv_chain_hash=e0["chain_hash"],
        state_bytes=b"st0" * 32,
    )

    allow_write = threading.Event()
    write_entered = threading.Event()
    opt_io = OptIO(adapter, max_pending=4, backpressure_policy="drop_write", num_workers=1)

    def write_k1() -> dict[str, object]:
        write_entered.set()
        allow_write.wait(timeout=5.0)
        _, e1, _ = store.put_block(
            namespace=ns,
            tenant_id="tenant-a",
            key=k1,
            block_index=1,
            prefix_hash=ph1,
            parent_key=k0,
            parent_chain_hash=e0["chain_hash"],
            kv_bytes=b"kv1" * 64,
        )
        assert e1 is not None
        store.put_snapshot(
            namespace=ns,
            tenant_id="tenant-a",
            key=k1,
            snapshot_boundary=256,
            kv_chain_hash=e1["chain_hash"],
            state_bytes=b"st1" * 32,
        )
        return {"committed": True}

    assert opt_io.submit_write("req-rw", write_k1) is True
    assert write_entered.wait(timeout=2.0)

    # Before link: k1 MUST be a clean miss
    b1_pre = store.get_block(namespace=ns, key=k1, bypass_l1=True)
    assert not b1_pre.found and not b1_pre.kv_corrupt and not b1_pre.index_corrupt

    # Let write commit, then cancel request -> committed version MUST remain intact!
    allow_write.set()
    assert opt_io.drain(timeout=5.0)
    wh = opt_io.cancel_request("req-rw")
    assert wh.wait(timeout=5.0)

    b1_post = store.get_block(namespace=ns, key=k1, bypass_l1=True)
    assert b1_post.found and not b1_post.kv_corrupt and not b1_post.index_corrupt and b1_post.index is not None
    assert b1_post.kv_bytes == b"kv1" * 64
    s1_post = store.get_snapshot(
        namespace=ns, key=k1, expected_kv_chain_hash=b1_post.index["chain_hash"], bypass_l1=True
    )
    assert s1_post.found and not s1_post.state_corrupt and not s1_post.index_corrupt and s1_post.state_bytes == b"st1" * 32
    opt_io.close()


def test_mock_cache_adapter_trace_and_zero_leaked_buffers() -> None:
    ccfg, ce, adapter = _make_adapter()
    seq = MockSequence(request_id="dummy-1", prompt_token_ids=list(range(1, 257)))

    adapter.restore_blocks(seq, [0, 1], b"A" * 128)
    adapter.restore_state(seq, 256, b"S" * 32)
    kv_cap = adapter.capture_blocks(seq, [0, 1])
    st_cap = adapter.capture_state(seq, 256)
    assert kv_cap == b"A" * 128 and st_cap == b"S" * 32

    b_kv = adapter.allocate_host_buffer(len(kv_cap))
    b_st = adapter.allocate_host_buffer(len(st_cap))
    ev = adapter.new_event()
    adapter.record_event(ev)
    assert adapter.wait_event(ev, timeout=2.0) is True
    assert adapter.leaked_buffers == 2

    adapter.release_host_buffer(b_kv)
    adapter.release_host_buffer(b_st)
    assert adapter.leaked_buffers == 0
    ops = [op for op, _ in adapter.call_trace]
    assert ops[:4] == ["restore_blocks", "restore_state", "capture_blocks", "capture_state"]


def test_p1_ext_zos_decode_mock_lag_and_keep_tokens(tmp_path: Path) -> None:
    """P1-ext ZOS decode mock: zos_lag=True -> 0 checkpoints; zos_lag=False -> decode_checkpoints > 0."""
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)
    ccfg = MockCacheConfig(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=32)

    # Prompt length 250 + 20 decode tokens = 270 -> crosses 256 boundary during decode!
    prompt = list(range(1, 251))

    # Case A: zos_lag=True -> must NOT persist decode checkpoints
    cfg_a = make_local_mock_config(tmp_path / "store_zos_lag", model_root=model_dir)
    conn_a = DeepInferConnector(cfg_a)
    eng_a = MockEngine(prefix_cache=conn_a, cache_config=ccfg, enable_zos_decode=True, zos_lag=True)
    out_a = eng_a.run_request(
        request_id="zos-lag",
        prompt_token_ids=prompt,
        sampling_params=MockSamplingParams(max_tokens=20, temperature=0.0, seq_seed=42),
        wait_writes_on_finish=True,
    )
    assert out_a.finish_stats is not None
    assert out_a.finish_stats["decode_checkpoints"] == 0
    assert conn_a.stats()["leaked_buffers"] == 0
    conn_a.close()

    # Case B: zos_lag=False -> persists decode checkpoint at 256 (decode_checkpoints >= 1)
    cfg_b = make_local_mock_config(tmp_path / "store_zos_ok", model_root=model_dir)
    conn_b = DeepInferConnector(cfg_b)
    eng_b = MockEngine(prefix_cache=conn_b, cache_config=ccfg, enable_zos_decode=True, zos_lag=False)
    out_b = eng_b.run_request(
        request_id="zos-ok",
        prompt_token_ids=prompt,
        sampling_params=MockSamplingParams(max_tokens=20, temperature=0.0, seq_seed=42),
        wait_writes_on_finish=True,
    )
    assert out_b.finish_stats is not None
    assert out_b.finish_stats["decode_checkpoints"] >= 1
    assert conn_b.stats()["decode_checkpoints"] >= 1
    assert conn_b.stats()["leaked_buffers"] == 0

    # Follow-up request with prompt containing the newly decode-persisted 256 tokens hits R=256!
    followup_prompt = prompt + out_b.output_token_ids[:10]
    out_b2 = eng_b.run_request(
        request_id="zos-followup",
        prompt_token_ids=followup_prompt,
        sampling_params=MockSamplingParams(max_tokens=4, temperature=0.0, seq_seed=42),
    )
    assert out_b2.prepare_result is not None
    assert out_b2.prepare_result.restorable_tokens == 256
    assert out_b2.prepare_result.state_restored is True
    conn_b.close()

    # Case C: YoCo keep_tokens=140 truncates decode boundary (270 - 140 = 130 -> boundary 128)
    cfg_c = make_local_mock_config(
        tmp_path / "store_zos_yoco",
        model_root=model_dir,
        yoco="mask",
        keep_tokens=140,
    )
    conn_c = DeepInferConnector(cfg_c)
    eng_c = MockEngine(prefix_cache=conn_c, cache_config=ccfg, enable_zos_decode=True, zos_lag=False)
    out_c = eng_c.run_request(
        request_id="zos-yoco",
        prompt_token_ids=prompt,
        sampling_params=MockSamplingParams(max_tokens=20, temperature=0.0, seq_seed=42),
        wait_writes_on_finish=True,
    )
    assert out_c.finish_stats is not None
    assert out_c.finish_stats["decode_checkpoints"] == 1
    conn_c.close()
