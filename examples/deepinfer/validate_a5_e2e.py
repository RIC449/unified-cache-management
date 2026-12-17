"""Phase 2 Ascend 950 (A5) Real-Engine E2E & Benchmark Validation Script.

Usage on Ascend 950 (A5) server:
  PYTHONPATH=/path/to/unified-cache-management:/path/to/DeepInfer \\
    python3 examples/deepinfer/validate_a5_e2e.py \\
      --model /models/DeepSeek-V4.1-Flash \\
      --store-root /mnt/nvme/ucm_a5_eval \\
      --profile local-single-node

Usage locally on CPU (verifies Q10 control flow, metrics deltas, and JSON report without NPU):
  python examples/deepinfer/validate_a5_e2e.py --dry-run-mock
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

from _bootstrap import ensure_paths

UCM_ROOT, DEEP_ROOT = ensure_paths()

from deepinfer.serving.engine_bridge import ExternalKVEngineBridge  # noqa: E402
from ucm.integration.deepinfer.testing import create_mock_model_dir, make_local_mock_config  # noqa: E402
from ucm.integration.deepinfer.ucm_config import load_ucm_config  # noqa: E402
from ucm.integration.deepinfer.ucm_connector import DeepInferConnector  # noqa: E402
from validate_local import _make_check, build_status_json  # noqa: E402


def _sha256_tokens(tokens: list[int]) -> str:
    buf = struct.pack(f"<{len(tokens)}I", *[int(t) & 0xFFFFFFFF for t in tokens])
    return hashlib.sha256(buf).hexdigest()


def run_dry_run_q10_validation() -> dict[str, Any]:
    """Local CPU dry-run exercising the exact Phase 2 Q10 + NPUCacheAdapter + ExternalKVEngineBridge path."""
    from types import SimpleNamespace

    from test_phase2_integration import _FakeRealCacheEngine, _FakeRealScheduler, _FakeRealSeq

    os.environ["DEEPINFER_BATCH_INVARIANT"] = "1"
    os.environ["DEEPINFER_ENABLE_MTP_VARLEN"] = "0"

    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ucm_a5_dryrun_") as td:
        tmp = Path(td)
        model_dir = tmp / "model"
        store_dir = tmp / "store"
        create_mock_model_dir(model_dir)

        cache_cfg = SimpleNamespace(
            block_size=128,
            num_gpu_blocks=256,
            bytes_per_block=256,
            bytes_of_state_per_seqs=0,
            lookahead_tokens=1,
        )
        par_cfg = SimpleNamespace(context_parallel_size=1)
        model_cfg = SimpleNamespace(
            model="DeepSeek-V4.1-Flash-Mock",
            revision="r1",
            dtype="bfloat16",
            model_cfg={"window_size": [128, -1]},
        )

        # Prompt L=520 -> kv_cap=512 -> Q10 expected_R = 512 - 128 = 384 (cap = floor(519/128)*128 = 512)
        prompt = list(range(100, 620))
        expected_r_q10 = 384

        # 1. Cold write
        ce1 = _FakeRealCacheEngine(num_gpu_blocks=256, bytes_per_block=256)
        sched1 = _FakeRealScheduler(num_gpu_blocks=256)
        conn1 = DeepInferConnector(
            make_local_mock_config(store_dir, model_root=model_dir, recompute_window=128, snapshot_interval_tokens=256)
        )
        bridge1 = ExternalKVEngineBridge(conn1)
        bridge1.initialize(ce1, cache_cfg, par_cfg, model_cfg)

        seq_cold = _FakeRealSeq(request_id="a5-cold", prompt_token_ids=prompt)
        bridge1.on_enqueue(seq_cold, sched1, user_id="a5-tenant")
        assert sched1.try_allocate_seq(seq_cold)
        meta = SimpleNamespace(seqlen_q=len(prompt), seqlen_k=len(prompt), is_last_prompt_chunk=True)
        out_s = SimpleNamespace(prompt_run=True, scheduled_seqs=[seq_cold], ignored_seqs=[])
        bridge1.on_post_schedule(out_s, [meta])
        for i in range(4):
            ce1.write_deterministic_block(seq_cold.block_table[i], prompt[: (i + 1) * 128])
        seq_cold.num_cached_tokens = len(prompt)
        bridge1.on_post_process(out_s, [meta])
        drained = conn1.drain(timeout=5.0)
        fin_cold = bridge1.on_finalize_seq(seq_cold)
        sched1.free_seq(seq_cold)
        st_cold = conn1.stats()
        cold_ok = (
            drained
            and fin_cold is not None
            and fin_cold["saved_tokens"] == 512
            and fin_cold["state_write_bytes"] == 0
            and st_cold["pending_writes"] == 0
            and st_cold["backpressure_drops"] == 0
            and st_cold["leaked_buffers"] == 0
        )
        checks.append(
            _make_check(
                "A5-DRYRUN-Q10-COLD-WRITE",
                priority="P0",
                status="PASS" if cold_ok else "FAIL",
                expected="saved_tokens=512, state_write_bytes=0, pending=0, drops=0, leaked=0",
                actual=f"saved={fin_cold['saved_tokens'] if fin_cold else -1}, state_w={fin_cold['state_write_bytes'] if fin_cold else -1}, leaked={st_cold['leaked_buffers']}",
                evidence="validate_a5_e2e.py --dry-run-mock",
            )
        )
        bridge1.close()

        # 2. Restart + Warm L2 read (`bypass_l1=True`)
        ce2 = _FakeRealCacheEngine(num_gpu_blocks=256, bytes_per_block=256)
        sched2 = _FakeRealScheduler(num_gpu_blocks=256)
        conn2 = DeepInferConnector(
            make_local_mock_config(
                store_dir, model_root=model_dir, recompute_window=128, snapshot_interval_tokens=256, bypass_l1=True
            )
        )
        bridge2 = ExternalKVEngineBridge(conn2)
        bridge2.initialize(ce2, cache_cfg, par_cfg, model_cfg)

        st_b = conn2.stats()
        seq_warm = _FakeRealSeq(request_id="a5-warm", prompt_token_ids=prompt)
        prep_w = bridge2.on_enqueue(seq_warm, sched2, user_id="a5-tenant")
        st_a = conn2.stats()
        d_hit = st_a["hit_tokens"] - st_b["hit_tokens"]
        d_read = st_a["store_read_bytes"] - st_b["store_read_bytes"]
        d_h2d = st_a["h2d_bytes"] - st_b["h2d_bytes"]
        warm_ok = (
            prep_w is not None
            and d_hit * 100 >= 99 * expected_r_q10
            and seq_warm.swa_valid_start == expected_r_q10
            and seq_warm.cached_hit_tokens == expected_r_q10
            and prep_w.state_restored is False
            and d_read == 4 * 256
            and d_h2d == 3 * 256
        )
        checks.append(
            _make_check(
                "A5-DRYRUN-Q10-WARM-L2-RESTART",
                priority="P0",
                status="PASS" if warm_ok else "FAIL",
                expected=f"R_q10={expected_r_q10}, swa_valid_start={expected_r_q10}, state_restored=False, d_read=1024, d_h2d=768",
                actual=f"R_q10={d_hit}, swa_valid_start={seq_warm.swa_valid_start}, state_restored={prep_w.state_restored}, d_read={d_read}, d_h2d={d_h2d}",
                evidence="validate_a5_e2e.py --dry-run-mock",
            )
        )
        bridge2.on_finalize_seq(seq_warm)
        sched2.free_seq(seq_warm)
        bridge2.close()

    return build_status_json(checks, profile="local-mock")


def _run_real_engine_once(
    engine: Any,
    prompt_token_ids: list[int],
    *,
    request_id: str,
    user_id: str = "a5-eval",
    max_tokens: int = 32,
    seq_seed: int = 12345,
) -> dict[str, Any]:
    """Drive DeepInfer `LLMEngine` for a single request and collect TTFT, total latency, and output tokens."""
    import numpy as np  # type: ignore[import-not-found]
    from deepinfer.sampling_params import SamplingParams  # type: ignore[import-not-found]

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seq_seed=seq_seed, ignore_eos=True)
    arr = np.asarray(prompt_token_ids, dtype=np.int32)
    t0 = time.perf_counter()
    engine.add_request(
        user_id=user_id,
        request_id=request_id,
        sampling_params=sp,
        prompt_token_ids=arr,
    )
    ttft_s: float | None = None
    output_tokens: list[int] = []
    while engine.has_unfinished_requests():
        outputs = engine.step()
        for out in outputs:
            if getattr(out, "request_id", None) == request_id:
                if ttft_s is None and getattr(out, "outputs", None):
                    ttft_s = time.perf_counter() - t0
                if getattr(out, "finished", False) and getattr(out, "outputs", None):
                    output_tokens = [int(t) for t in out.outputs[0].token_ids]
    total_s = time.perf_counter() - t0
    return {
        "request_id": request_id,
        "ttft_s": round(ttft_s if ttft_s is not None else total_s, 6),
        "total_s": round(total_s, 6),
        "output_tokens": output_tokens,
        "output_token_sha256": _sha256_tokens(output_tokens),
    }


def run_real_a5_validation(
    *,
    model_path: str,
    store_root: str,
    profile: str = "local-single-node",
    prompt_len: int = 4096,
    max_tokens: int = 32,
    recompute_window: int = 128,
) -> dict[str, Any]:
    """Run real Ascend 950 (A5) DeepInfer LLMEngine E2E validation (baseline -> cold -> warm L2 -> restart)."""
    os.environ["DEEPINFER_BATCH_INVARIANT"] = "1"
    os.environ["DEEPINFER_ENABLE_MTP_VARLEN"] = "0"

    from deepinfer.engine.arg_utils import EngineArgs  # type: ignore[import-not-found]
    from deepinfer.engine.llm_engine import LLMEngine  # type: ignore[import-not-found]

    store_path = Path(store_root)
    if store_path.exists():
        shutil.rmtree(store_path)
    store_path.mkdir(parents=True, exist_ok=True)

    # Deterministic synthetic token prompt of length `prompt_len` (avoids special token IDs 0..99)
    prompt = [100 + ((i * 37 + 13) % 10000) for i in range(prompt_len)]
    checks: list[dict[str, Any]] = []

    engine_args = EngineArgs(model=model_path)

    # 1. Baseline (prefix_cache=None)
    eng_base = LLMEngine.from_engine_args(engine_args, prefix_cache=None)
    base_blocks = int(eng_base.cache_config.num_gpu_blocks or 0)
    res_base = _run_real_engine_once(eng_base, prompt, request_id="a5-base", max_tokens=max_tokens)
    del eng_base

    # 2. Cold write with UCM connector (Q10 auto-enabled for real CacheEngine)
    ucm_cfg = load_ucm_config(
        profile=profile,
        cli_overrides={
            "root": str(store_path),
            "model_root": model_path,
            "recompute_window": recompute_window,
            "bypass_l1": True,
        },
        ucm_repo_root=UCM_ROOT,
        runtime_check=True,
    )
    conn1 = DeepInferConnector(ucm_cfg)
    eng_ucm = LLMEngine.from_engine_args(engine_args, prefix_cache=conn1)
    ucm_blocks = int(eng_ucm.cache_config.num_gpu_blocks or 0)
    hbm_delta = abs(ucm_blocks - base_blocks) / max(1, base_blocks)
    checks.append(
        _make_check(
            "A5-HBM-SLOTS-DELTA",
            priority="P0",
            status="PASS" if hbm_delta <= 0.05 else "FAIL",
            expected="relative num_gpu_blocks delta <= 5% (provisional target)",
            actual=f"base={base_blocks}, ucm={ucm_blocks}, rel_delta={hbm_delta:.4f}",
            evidence="validate_a5_e2e.py",
        )
    )

    res_cold = _run_real_engine_once(eng_ucm, prompt, request_id="a5-cold", max_tokens=max_tokens)
    drained = conn1.drain(timeout=30.0)
    st_cold = conn1.stats()
    checks.append(
        _make_check(
            "A5-COLD-WRITE",
            priority="P0",
            status="PASS"
            if (drained and st_cold["pending_writes"] == 0 and st_cold["backpressure_drops"] == 0 and st_cold["leaked_buffers"] == 0)
            else "FAIL",
            expected="drained=True, pending=0, drops=0, leaked=0",
            actual=f"ttft={res_cold['ttft_s']}s, pending={st_cold['pending_writes']}, drops={st_cold['backpressure_drops']}, leaked={st_cold['leaked_buffers']}",
            evidence="validate_a5_e2e.py",
        )
    )

    # 3. Warm read (L2 bypass_l1=True)
    st_b = conn1.stats()
    res_warm = _run_real_engine_once(eng_ucm, prompt, request_id="a5-warm", max_tokens=max_tokens)
    st_a = conn1.stats()
    d_hit = st_a["hit_tokens"] - st_b["hit_tokens"]
    d_read = st_a["store_read_bytes"] - st_b["store_read_bytes"]
    expected_r_q10 = max(0, ((prompt_len // 128) * 128) - recompute_window)
    checks.append(
        _make_check(
            "A5-WARM-READ-L2",
            priority="P0",
            status="PASS" if (d_hit * 100 >= 99 * expected_r_q10 and d_read > 0) else "FAIL",
            expected=f"delta_hit_tokens*100>=99*{expected_r_q10}, delta_store_read_bytes>0",
            actual=f"delta_hit={d_hit}, delta_store_read={d_read}, ttft_cold={res_cold['ttft_s']}s -> ttft_warm={res_warm['ttft_s']}s",
            evidence="validate_a5_e2e.py",
        )
    )
    eng_ucm.close_prefix_cache()
    del eng_ucm

    # 4. Restart recovery
    conn2 = DeepInferConnector(ucm_cfg)
    eng_rst = LLMEngine.from_engine_args(engine_args, prefix_cache=conn2)
    res_rst = _run_real_engine_once(eng_rst, prompt, request_id="a5-restart", max_tokens=max_tokens)
    eng_rst.close_prefix_cache()
    del eng_rst

    # 5. Determinism across baseline / cold / warm / restart
    shas = {res_base["output_token_sha256"], res_cold["output_token_sha256"], res_warm["output_token_sha256"], res_rst["output_token_sha256"]}
    checks.append(
        _make_check(
            "A5-DETERMINISM",
            priority="P0",
            status="PASS" if len(shas) == 1 else "FAIL",
            expected="identical output_token_sha256 across baseline/cold/warm/restart",
            actual=f"unique_hashes={len(shas)}, sha256={res_base['output_token_sha256'][:16]}...",
            evidence="validate_a5_e2e.py",
        )
    )

    return build_status_json(checks, profile=profile)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ascend 950 (A5) Phase 2 DeepInfer x UCM E2E validation.")
    parser.add_argument("--dry-run-mock", action="store_true", help="Run CPU Q10 dry-run without NPU/torch.")
    parser.add_argument("--model", type=str, default=None, help="Path to real model directory on A5 server.")
    parser.add_argument("--store-root", type=str, default="/tmp/ucm_a5_eval", help="L2 POSIX store root.")
    parser.add_argument("--profile", type=str, default="local-single-node", help="UCM profile name.")
    parser.add_argument("--prompt-len", type=int, default=4096, help="Prompt token length for E2E.")
    parser.add_argument("--max-tokens", type=int, default=32, help="Max decode tokens.")
    parser.add_argument("--recompute-window", type=int, default=128, help="Q10 recompute_window (multiple of 128).")
    parser.add_argument(
        "--status-out",
        type=str,
        default=str(Path(__file__).resolve().parent / "reports" / "status_a5.json"),
        help="Output JSON status path.",
    )
    args = parser.parse_args(argv)

    if args.dry_run_mock:
        status = run_dry_run_q10_validation()
    else:
        if not args.model:
            parser.error("--model is required unless --dry-run-mock is specified")
        status = run_real_a5_validation(
            model_path=args.model,
            store_root=args.store_root,
            profile=args.profile,
            prompt_len=args.prompt_len,
            max_tokens=args.max_tokens,
            recompute_window=args.recompute_window,
        )

    out_path = Path(args.status_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for c in status["checks"]:
        print(f"  {c['priority']:6s} [{c['status']:4s}] {c['id']}: {c['actual']}")
    print(f"Summary: {status['summary']} | exit_code={status['exit_code']} | wrote={out_path}")
    return int(status["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
