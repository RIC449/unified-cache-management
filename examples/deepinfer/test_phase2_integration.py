"""Phase 2 integration tests: NPUCacheAdapter, Q10 R_q10 mode, ExternalKVEngineBridge & ConfigView."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from _bootstrap import ensure_paths

ensure_paths()

from deepinfer.serving.engine_bridge import (  # noqa: E402
    ExternalKVEngineBridge,
    build_external_kv_config_view,
)
from deepinfer.serving.spi import ERR_LAYOUT_MISMATCH, SpiError as DeepSpiError  # noqa: E402
from ucm.integration.deepinfer.spi import RequestContext, SpiError  # noqa: E402
from ucm.integration.deepinfer.testing import create_mock_model_dir, make_local_mock_config  # noqa: E402
from ucm.integration.deepinfer.ucm_connector import DeepInferConnector  # noqa: E402
from ucm.integration.deepinfer.ucm_npu_cache_adapter import NPUCacheAdapter, is_real_cache_engine  # noqa: E402


class _FakeRealCacheEngine:
    """Mimics DeepInfer's real `CacheEngine` exposing `[num_gpu_blocks, bytes_per_block]` uint8 `gpu_blocks`."""

    def __init__(self, num_gpu_blocks: int = 128, bytes_per_block: int = 64) -> None:
        self.num_gpu_blocks = num_gpu_blocks
        self.bytes_per_block = bytes_per_block
        # Flat list of mutable bytearrays matching 2D uint8 [num_gpu_blocks, bytes_per_block] indexing
        self.gpu_blocks: list[bytearray] = [bytearray(bytes_per_block) for _ in range(num_gpu_blocks)]
        self.gpu_states = None

    def write_deterministic_block(self, phys_id: int, tokens: list[int]) -> bytes:
        raw = struct.pack(f"<{len(tokens)}I", *tokens)
        digest = hashlib.blake2b(b"phase2-kv:" + raw, digest_size=32).digest()
        data = (digest * ((self.bytes_per_block // 32) + 1))[: self.bytes_per_block]
        self.gpu_blocks[phys_id][:] = data
        return data


class _FakeRealScheduler:
    """Mimics DeepInfer's C++ `Scheduler` with `try_allocate_seq` and `free_seq`."""

    def __init__(self, num_gpu_blocks: int = 128, *, fail_alloc: bool = False) -> None:
        self.free_blocks: list[int] = list(range(num_gpu_blocks))
        self.fail_alloc = fail_alloc
        self.freed_seqs: list[str] = []

    def try_allocate_seq(self, seq: Any) -> bool:
        if self.fail_alloc:
            return False
        need = (len(seq.prompt_token_ids) + seq.block_size - 1) // seq.block_size
        if len(self.free_blocks) < need:
            return False
        seq.block_table = [self.free_blocks.pop(0) for _ in range(need)]
        seq.state_id = 1
        return True

    def free_seq(self, seq: Any) -> None:
        self.freed_seqs.append(seq.request_id)
        self.free_blocks.extend(seq.block_table)
        seq.block_table = []
        seq.state_id = -1


@dataclass
class _FakeRealSeq:
    request_id: str
    prompt_token_ids: list[int]
    block_size: int = 128
    block_table: list[int] = field(default_factory=list)
    num_cached_tokens: int = 0
    cached_hit_tokens: int = 0
    swa_valid_start: int = 0
    state_id: int = -1
    chunk_checkpoints: list[int] = field(default_factory=list)
    finished: bool = False

    def get_len(self) -> int:
        return len(self.prompt_token_ids)

    def get_prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    def is_finished(self) -> bool:
        return self.finished


def test_external_kv_config_view_and_cp_guard() -> None:
    cache_cfg = SimpleNamespace(
        block_size=128,
        num_gpu_blocks=256,
        bytes_per_block=64,
        bytes_of_state_per_seqs=0,
        lookahead_tokens=1,
    )
    model_cfg = SimpleNamespace(
        model="DeepSeek-V4.1-Flash",
        revision="r1",
        dtype="bfloat16",
        model_cfg={"window_size": [128, -1], "num_nextn_predict_layers": 5},
    )
    # Valid cp_size=1
    view = build_external_kv_config_view(cache_cfg, SimpleNamespace(context_parallel_size=1), model_cfg)
    assert view.block_size == 128 and view.cp_size == 1 and view.lookahead_tokens == 1 and view.window_size == 128

    # Missing cp_size -> Fail-Closed ERR_LAYOUT_MISMATCH
    with pytest.raises(DeepSpiError) as ei:
        build_external_kv_config_view(cache_cfg, SimpleNamespace(), model_cfg)
    assert ei.value.code == ERR_LAYOUT_MISMATCH


def test_npu_cache_adapter_block_table_capture_restore_and_bounds() -> None:
    ce = _FakeRealCacheEngine(num_gpu_blocks=16, bytes_per_block=64)
    cfg = SimpleNamespace(block_size=128, bytes_per_block=64, bytes_of_state_per_seqs=0)
    assert is_real_cache_engine(ce) is True

    adapter = NPUCacheAdapter(ce, cfg, persist_state=False, record_trace=True)
    seq = _FakeRealSeq(request_id="r-npu", prompt_token_ids=list(range(1, 257)), block_table=[5, 11])
    b0 = ce.write_deterministic_block(5, seq.prompt_token_ids[:128])
    b1 = ce.write_deterministic_block(11, seq.prompt_token_ids[128:256])

    captured = adapter.capture_blocks(seq, [0, 1])
    assert captured == b0 + b1
    # Q10 default: capture_state returns empty bytes
    assert adapter.capture_state(seq, 256) == b""

    # Restore into a fresh sequence mapped to different physical blocks [2, 9]
    seq2 = _FakeRealSeq(request_id="r-npu-2", prompt_token_ids=list(range(1, 257)), block_table=[2, 9])
    adapter.restore_blocks(seq2, [0, 1], captured)
    assert bytes(ce.gpu_blocks[2]) == b0
    assert bytes(ce.gpu_blocks[9]) == b1
    assert adapter.leaked_buffers == 0

    # Out-of-bounds physical block id raises IndexError
    bad_seq = _FakeRealSeq(request_id="bad", prompt_token_ids=list(range(1, 129)), block_table=[999])
    with pytest.raises(IndexError):
        adapter.capture_blocks(bad_seq, [0])


def test_phase2_q10_bridge_end_to_end_reserve_cap_and_try_allocate_fallback(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    create_mock_model_dir(model_dir)
    ce = _FakeRealCacheEngine(num_gpu_blocks=128, bytes_per_block=64)
    sched = _FakeRealScheduler(num_gpu_blocks=128)

    cache_cfg = SimpleNamespace(
        block_size=128,
        num_gpu_blocks=128,
        bytes_per_block=64,
        bytes_of_state_per_seqs=0,
        lookahead_tokens=1,
    )
    par_cfg = SimpleNamespace(context_parallel_size=1)
    model_cfg = SimpleNamespace(model="test-model", revision="r1", dtype="bfloat16", model_cfg={"window_size": [128, -1]})

    cfg = make_local_mock_config(
        tmp_path / "store_q10",
        model_root=model_dir,
        recompute_window=128,
        snapshot_interval_tokens=256,
    )
    conn = DeepInferConnector(cfg)
    bridge = ExternalKVEngineBridge(conn)
    bridge.initialize(ce, cache_cfg, par_cfg, model_cfg)
    assert conn.q10_mode is True

    # 1. Cold prefill of L=512 (exact multiple of 128) -> Q10 persists KV-only blocks 0..3 (state_write_bytes == 0!)
    prompt = list(range(1, 513))
    seq1 = _FakeRealSeq(request_id="q10-cold", prompt_token_ids=prompt)
    prep1 = bridge.on_enqueue(seq1, sched, user_id="tenant-a")
    assert prep1.resumed_tokens == 0 and prep1.state_restored is False
    # Scheduler allocates blocks on first prefill
    assert sched.try_allocate_seq(seq1) is True
    meta1 = SimpleNamespace(seqlen_q=512, seqlen_k=512, is_last_prompt_chunk=True)
    sched_out1 = SimpleNamespace(prompt_run=True, scheduled_seqs=[seq1], ignored_seqs=[])
    bridge.on_post_schedule(sched_out1, [meta1])
    # Simulate forward writing KV into physical blocks
    expected_blks = [ce.write_deterministic_block(seq1.block_table[i], prompt[: (i + 1) * 128]) for i in range(4)]
    seq1.num_cached_tokens = 512
    bridge.on_post_process(sched_out1, [meta1])
    assert conn.drain(timeout=5.0) is True
    fin1 = bridge.on_finalize_seq(seq1)
    sched.free_seq(seq1)
    assert fin1 is not None
    assert fin1["saved_tokens"] == 512
    assert fin1["state_write_bytes"] == 0
    assert fin1["store_write_bytes"] == 4 * 64

    # 2. Warm prefill of L=512 -> kv_matched=512, recompute_window=128, reserve=1 -> cap=384, R_q10=384!
    #    `prepare()` pre-allocates via `scheduler.try_allocate_seq`, restores blocks 0..2, sets swa_valid_start=384!
    seq2 = _FakeRealSeq(request_id="q10-warm", prompt_token_ids=prompt)
    prep2 = bridge.on_enqueue(seq2, sched, user_id="tenant-a")
    assert prep2.kv_matched_tokens == 512
    assert prep2.restorable_tokens == 384
    assert prep2.resumed_tokens == 384
    assert prep2.state_restored is False
    assert prep2.state_restored_tokens == 0
    assert seq2.num_cached_tokens == 384
    assert seq2.cached_hit_tokens == 384
    assert seq2.swa_valid_start == 384
    assert len(seq2.block_table) == 4
    # Verify exact bytes restored into seq2's pre-allocated physical blocks 0..2
    for i in range(3):
        assert bytes(ce.gpu_blocks[seq2.block_table[i]]) == expected_blks[i]
    # Simulate aborted waiting seq moving to ignored_seqs -> bridge cancels & finishes cleanly
    ignored_out = SimpleNamespace(prompt_run=True, scheduled_seqs=[], ignored_seqs=[seq2])
    bridge.on_post_process(ignored_out, [])
    sched.free_seq(seq2)

    # 3. try_allocate_seq returns False -> clean degraded fallback R=0 without crashing!
    sched_full = _FakeRealScheduler(num_gpu_blocks=128, fail_alloc=True)
    seq3 = _FakeRealSeq(request_id="q10-oom", prompt_token_ids=prompt)
    prep3 = bridge.on_enqueue(seq3, sched_full, user_id="tenant-a")
    assert prep3.resumed_tokens == 0
    assert prep3.degraded is True
    assert prep3.detail == "try_allocate_seq_failed"
    assert seq3.num_cached_tokens == 0 and seq3.swa_valid_start == 0
    bridge.on_finalize_seq(seq3)

    # 4. cp_size > 1 rejected Fail-Closed at initialize()!
    conn_cp = DeepInferConnector(make_local_mock_config(tmp_path / "store_cp", model_root=model_dir))
    bridge_cp = ExternalKVEngineBridge(conn_cp)
    with pytest.raises(SpiError) as ei:
        bridge_cp.initialize(ce, cache_cfg, SimpleNamespace(context_parallel_size=2), model_cfg)
    assert ei.value.code == ERR_LAYOUT_MISMATCH

    bridge.close()


def test_deepinfer_ucm_zero_vllm_dependency():
    """DeepInfer + UCM integration must never import vllm or emit vllm_ascend metadata."""
    import sys

    assert "vllm" not in sys.modules
    assert "vllm_ascend" not in sys.modules

    from validate_local import build_status_json

    status = build_status_json(
        [
            {
                "id": "DUMMY-P0",
                "priority": "P0",
                "status": "PASS",
                "reason": None,
                "actual": "ok",
                "duration_ms": 1,
                "artifact": "",
            }
        ],
        profile="local-mock",
    )
    assert "vllm_ascend" not in status["versions"]
    assert status["versions"]["deepinfer"] == "0.1.0"

