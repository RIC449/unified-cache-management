"""Local CPU E2E validation for DeepInfer x UCM Phase 1 Normal mode (U-P1-12 / Appendix F).

Verifies end-to-end:
1. Cold write + drain (`pending_writes == 0`, `backpressure_drops == 0`, `leaked_buffers == 0`)
2. Warm read (L1 & explicit `bypass_l1=True` L2 window delta: integer `hit_tokens * 100 >= 99 * expected_R`,
   `hit_requests == 1`, `state_restored == True`, exact `Δstore_read_bytes` & `Δh2d_bytes`)
3. Suffix switch (`A+B` -> `A+C` hitting prefix `A` with `R == |A|`)
4. Restart recovery (new `NormalEngineLoop` + new `DeepInferConnector` with `bypass_l1=True`, verifying L2 `store_read_bytes`, `R == expected_R`, `state_restored == True`)
5. Determinism (`prefix_cache=None` vs cold vs warm vs restart: identical `output_token_sha256` with `temperature=0`, fixed `seq_seed`, `DEEPINFER_BATCH_INVARIANT=1`, `DEEPINFER_ENABLE_MTP_VARLEN=0`)
6. Fault injection E2E: bad KV block, bad State fallback (including exact L2 read byte accounting), `matched > R` KV-only tail, read timeout fallback (with pre-timeout L2 byte accounting)
7. P1-ext: ZOS decode mock (`zos_lag=True` -> 0, `zos_lag=False` -> `decode_checkpoints > 0`) & real `xxh3_64` probe
8. Emits strict Appendix F compliant `status.json` (`p1_ext_status in {"PASS", "FAIL", "SKIP"}`, allowlist + mandatory `reason` enforcement, P1-ext non-PASS warnings, exact `summary` conservation & `exit_code`).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from _bootstrap import ensure_paths

UCM_ROOT, DEEP_ROOT = ensure_paths()

from deepinfer.serving.engine_core.loop import NormalEngineLoop, NormalServingRequest  # noqa: E402
from deepinfer.serving.mock_engine import MockCacheConfig, MockSamplingParams  # noqa: E402
from ucm.integration.deepinfer.spi import ERR_CHECKSUM_ALGO_UNSUPPORTED, SpiError  # noqa: E402
from ucm.integration.deepinfer.testing import create_mock_model_dir, make_local_mock_config  # noqa: E402
from ucm.integration.deepinfer.ucm_block_hasher import compute_prefix_chain  # noqa: E402
from ucm.integration.deepinfer.ucm_checksum import compute_checksum, verify_checksum  # noqa: E402
from ucm.integration.deepinfer.ucm_connector import DeepInferConnector  # noqa: E402
from ucm.integration.deepinfer.ucm_store import PosixBlockStore, TieredBackend, root_parent_chain_hash  # noqa: E402

# Appendix F pre-registered SKIP/DEGRADED allowlist
ALLOWED_P0_SKIP_REFS: frozenset[str] = frozenset(
    {
        "platform:windows-no-dir-fsync",
        "platform:windows-no-posix-0700",
        "platform:windows-no-o-direct",
    }
)
ALLOWED_P1_EXT_SKIP_REFS: frozenset[str] = frozenset(
    {
        "p1ext:xxh3_64",
        "p1ext:zos-mock",
    }
)
ALLOWED_SKIP_REFS: frozenset[str] = ALLOWED_P0_SKIP_REFS | ALLOWED_P1_EXT_SKIP_REFS
VALID_P1_EXT_STATUS: frozenset[str] = frozenset({"PASS", "FAIL", "SKIP"})


def _git_info(repo: Path) -> tuple[str, str]:
    try:
        head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return head, branch
    except Exception:
        return "unknown", "unknown"


def _make_check(
    check_id: str,
    *,
    priority: str,
    status: str,
    expected: str,
    actual: str,
    evidence: str = "reports/status.json",
    reason: str | None = None,
    allowed_skip_ref: str | None = None,
) -> dict[str, Any]:
    return {
        "id": check_id,
        "priority": priority,
        "status": status,
        "expected": expected,
        "actual": actual,
        "evidence": evidence,
        "platform": platform.system(),
        "reason": reason,
        "allowed_skip_ref": allowed_skip_ref,
    }


def _is_valid_allowed_skip(check: dict[str, Any], allowlist: frozenset[str]) -> bool:
    ref = check.get("allowed_skip_ref")
    reason = check.get("reason")
    return isinstance(ref, str) and ref in allowlist and isinstance(reason, str) and bool(reason.strip())


def build_status_json(
    checks: list[dict[str, Any]],
    *,
    profile: str = "local-mock",
    extra_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble strict Appendix F compliant `status.json` with allowlist, reason, and exit_code enforcement."""
    ucm_head, ucm_branch = _git_info(UCM_ROOT)
    deep_head, _ = _git_info(DEEP_ROOT)

    p0_checks = [c for c in checks if c["priority"] == "P0"]
    p1_checks = [c for c in checks if c["priority"] == "P1-ext"]

    p0_pass = 0
    p0_fail = 0
    p0_skip_allowed = 0
    p0_degraded_allowed = 0
    p0_unallowed = 0
    warnings: list[str] = list(extra_warnings or [])

    for c in p0_checks:
        st = c["status"]
        if st == "PASS":
            p0_pass += 1
        elif st == "FAIL":
            p0_fail += 1
        elif st == "SKIP":
            if _is_valid_allowed_skip(c, ALLOWED_P0_SKIP_REFS):
                p0_skip_allowed += 1
            else:
                p0_unallowed += 1
                warnings.append(
                    f"Unallowed P0 SKIP on {c['id']}: ref={c.get('allowed_skip_ref')!r}, reason={c.get('reason')!r}"
                )
        elif st == "DEGRADED":
            if _is_valid_allowed_skip(c, ALLOWED_P0_SKIP_REFS):
                p0_degraded_allowed += 1
            else:
                p0_unallowed += 1
                warnings.append(
                    f"Unallowed P0 DEGRADED on {c['id']}: ref={c.get('allowed_skip_ref')!r}, reason={c.get('reason')!r}"
                )
        else:
            p0_fail += 1

    p1_pass = 0
    p1_fail = 0
    p1_skip = 0
    for c in p1_checks:
        st = c["status"]
        if st == "PASS":
            p1_pass += 1
        elif st == "FAIL":
            p1_fail += 1
            warnings.append(f"P1-ext FAIL on {c['id']}: {c.get('actual', '')}")
        elif st in ("SKIP", "DEGRADED"):
            p1_skip += 1
            warnings.append(
                f"P1-ext {st} on {c['id']} (ref={c.get('allowed_skip_ref')!r}): {c.get('reason') or c.get('actual', '')}"
            )
        else:
            p1_fail += 1
            warnings.append(f"P1-ext invalid status {st!r} on {c['id']}")

    assert p0_pass + p0_fail + p0_skip_allowed + p0_degraded_allowed + p0_unallowed == len(p0_checks)
    assert p1_pass + p1_fail + p1_skip == len(p1_checks)

    # Appendix F frozen 3-value enum: p1_ext_status in {"PASS", "FAIL", "SKIP"}
    if p1_fail > 0:
        p1_ext_status = "FAIL"
    elif p1_pass == 0 and p1_skip > 0:
        p1_ext_status = "SKIP"
    elif p1_skip > 0:
        # Mixed PASS + SKIP without FAIL -> "SKIP" if any P1-ext item was skipped (non-blocking, explicit in warnings)
        p1_ext_status = "SKIP"
    else:
        p1_ext_status = "PASS"
    assert p1_ext_status in VALID_P1_EXT_STATUS

    exit_code = 0 if (p0_fail == 0 and p0_unallowed == 0) else 1

    now_iso = datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")
    is_windows = platform.system().lower().startswith("win")
    known_limits = [
        "Linux dir fsync / 0700 / O_DIRECT: SKIP on Windows (Phase 2 Linux/950 first-step re-verification)"
        if is_windows
        else "Host POSIX capabilities probed directly; Ascend 950 real NPU kernel [pending 950 verification]",
        "xxh3_64: P1-ext (optional xxhash package; CHECKSUM_ALGO_UNSUPPORTED verified when absent)",
        "ZOS decode mock: P1-ext (real Ascend 950 ZOS stream verification in Phase 2)",
        "MockEngine CPU path only; real DeepInfer LLMEngine / HBM / P/D RDMA are Phase 2/3 scope",
    ]
    for c in p1_checks:
        if c["status"] == "FAIL":
            known_limits.append(f"P1-ext FAIL: {c['id']} ({c.get('actual', '')})")

    return {
        "schema_version": 1,
        "phase": "Phase 1",
        "generated_at": now_iso,
        "git": {
            "ucm_head": ucm_head,
            "deepinfer_head": deep_head,
            "ucm_branch": ucm_branch,
        },
        "env": {
            "os": platform.system(),
            "python": platform.python_version(),
            "wsl": shutil.which("wsl") is not None and not is_windows,
            "docker": shutil.which("docker") is not None,
        },
        "versions": {
            "ucm": "0.11.0",
            "vllm_ascend": "not-installed (target: 0.34.0; user baseline image: 0.34.0rc1-a5)",
            "baseline_commit": "cdd32f0",
        },
        "config_fingerprint": {
            "profile": profile,
            "layout": [128, 128, 1, "bfloat16"],
            "checksum": "crc32c",
            "keep_tokens": 0,
            "keep_tokens_conservative": False,
            "mtp": False,
            "mtp_varlen": False,
            "zos": False,
        },
        "checks": checks,
        "summary": {
            "p0_total": len(p0_checks),
            "p0_pass": p0_pass,
            "p0_fail": p0_fail,
            "p0_skip_allowed": p0_skip_allowed,
            "p0_degraded_allowed": p0_degraded_allowed,
            "p0_unallowed_skip_or_degraded": p0_unallowed,
            "p1_ext_total": len(p1_checks),
            "p1_ext_pass": p1_pass,
            "p1_ext_fail": p1_fail,
            "p1_ext_skip": p1_skip,
        },
        "p1_ext_status": p1_ext_status,
        "exit_code": exit_code,
        "warnings": warnings,
        "known_limits": known_limits,
    }


def _probe_posix_capabilities() -> list[dict[str, Any]]:
    """Probe POSIX dir fsync, 0700 modes, and O_DIRECT (allowed SKIP on Windows; REAL probe on POSIX)."""
    is_windows = platform.system().lower().startswith("win")
    out: list[dict[str, Any]] = []
    if is_windows:
        for cid, ref, desc in (
            ("PLATFORM-POSIX-DIR-FSYNC", "platform:windows-no-dir-fsync", "POSIX directory fd fsync"),
            ("PLATFORM-POSIX-0700-PERMS", "platform:windows-no-posix-0700", "POSIX 0700/0600 file modes"),
            ("PLATFORM-POSIX-O-DIRECT", "platform:windows-no-o-direct", "POSIX O_DIRECT aligned I/O"),
        ):
            out.append(
                _make_check(
                    cid,
                    priority="P0",
                    status="SKIP",
                    expected=f"{desc} (re-verified on Linux/950 in Phase 2)",
                    actual="SKIP on Windows",
                    evidence="validate_local.py",
                    reason="Windows host does not support this POSIX syscall/permission semantic",
                    allowed_skip_ref=ref,
                )
            )
        return out

    # Real POSIX probes on Linux/macOS (never hardcode PASS!)
    with tempfile.TemporaryDirectory(prefix="ucm_posix_probe_") as td:
        td_path = Path(td)
        # 1. Real dir fsync
        dir_ok = False
        dir_detail = ""
        try:
            flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            fd = os.open(str(td_path), flags)
            try:
                os.fsync(fd)
                dir_ok = True
                dir_detail = "os.fsync(dir_fd) succeeded"
            finally:
                os.close(fd)
        except OSError as exc:
            dir_detail = f"os.fsync(dir_fd) failed: {exc}"
        out.append(
            _make_check(
                "PLATFORM-POSIX-DIR-FSYNC",
                priority="P0",
                status="PASS" if dir_ok else "FAIL",
                expected="os.fsync(dir_fd) succeeds on POSIX host",
                actual=dir_detail,
                evidence="validate_local.py",
            )
        )

        # 2. Real 0700/0600 mode check
        mode_ok = False
        mode_detail = ""
        try:
            sub = td_path / "m700"
            sub.mkdir(mode=0o700)
            os.chmod(sub, 0o700)
            f600 = sub / "f600"
            f600.write_bytes(b"ok")
            os.chmod(f600, 0o600)
            dm = sub.stat().st_mode & 0o777
            fm = f600.stat().st_mode & 0o777
            mode_ok = dm == 0o700 and fm == 0o600
            mode_detail = f"dir={oct(dm)}, file={oct(fm)}"
        except OSError as exc:
            mode_detail = f"chmod/stat failed: {exc}"
        out.append(
            _make_check(
                "PLATFORM-POSIX-0700-PERMS",
                priority="P0",
                status="PASS" if mode_ok else "FAIL",
                expected="dir mode 0o700 and file mode 0o600 verified via stat",
                actual=mode_detail,
                evidence="validate_local.py",
            )
        )

        # 3. Real O_DIRECT open probe (filesystem-dependent; may fail on tmpfs)
        odir_ok = False
        odir_detail = ""
        if hasattr(os, "O_DIRECT"):
            probe_f = td_path / "odirect.bin"
            try:
                fd = os.open(str(probe_f), os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o600)
                os.close(fd)
                odir_ok = True
                odir_detail = "os.open(..., O_DIRECT) succeeded"
            except OSError as exc:
                odir_detail = f"O_DIRECT rejected by filesystem: {exc}"
        else:
            odir_detail = "os.O_DIRECT not available on this OS"
        out.append(
            _make_check(
                "PLATFORM-POSIX-O-DIRECT",
                priority="P0",
                status="PASS" if odir_ok else "FAIL",
                expected="os.open with O_DIRECT supported on local POSIX filesystem",
                actual=odir_detail,
                evidence="validate_local.py",
            )
        )
    return out


def run_e2e_validation(*, reports_dir: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all Phase 1 local E2E checks and return `(checks, details)`."""
    os.environ["DEEPINFER_BATCH_INVARIANT"] = "1"
    os.environ["DEEPINFER_ENABLE_MTP_VARLEN"] = "0"

    checks: list[dict[str, Any]] = []
    details: dict[str, Any] = {}

    ccfg = MockCacheConfig(block_size=128, bytes_per_block=256, bytes_of_state_per_seqs=64, num_gpu_blocks=512)
    sampling = MockSamplingParams(max_tokens=16, temperature=0.0, seq_seed=12345)

    # Prompt A+B: 520 tokens -> expected_R = 512 (snapshots at 256, 512 with interval=256)
    prefix_a = list(range(100, 356))  # 256 tokens
    suffix_b = list(range(1000, 1264))  # 264 tokens -> total 520 tokens
    suffix_c = list(range(2000, 2264))  # 264 tokens -> total 520 tokens
    prompt_ab = prefix_a + suffix_b
    prompt_ac = prefix_a + suffix_c
    expected_r = 512
    expected_l2_bytes = (expected_r // 128) * ccfg.bytes_per_block + ccfg.bytes_of_state_per_seqs  # 1088

    with tempfile.TemporaryDirectory(prefix="ucm_validate_e2e_") as tmpdir:
        tmp = Path(tmpdir)
        model_dir = tmp / "model"
        store_dir = tmp / "store"
        create_mock_model_dir(model_dir)

        # 0. Baseline without prefix_cache (`prefix_cache=None`)
        loop_base = NormalEngineLoop(prefix_cache=None, cache_config=ccfg, max_num_batched_tokens=256)
        out_base_ab = loop_base.submit_sync(NormalServingRequest("base-ab", prompt_ab, sampling_params=sampling))
        out_base_ac = loop_base.submit_sync(NormalServingRequest("base-ac", prompt_ac, sampling_params=sampling))
        loop_base.close()

        # 1. Cold write + drain
        cfg1 = make_local_mock_config(store_dir, model_root=model_dir, snapshot_interval_tokens=256)
        conn1 = DeepInferConnector(cfg1)
        loop1 = NormalEngineLoop(prefix_cache=conn1, cache_config=ccfg, max_num_batched_tokens=256)

        st_before_cold = conn1.stats()
        out_cold = loop1.submit_sync(
            NormalServingRequest("e2e-cold", prompt_ab, sampling_params=sampling),
            wait_writes_on_finish=True,
        )
        st_after_cold = conn1.stats()
        cold_ok = (
            out_cold.prepare_result is not None
            and out_cold.prepare_result.resumed_tokens == 0
            and st_after_cold["pending_writes"] == 0
            and (st_after_cold["backpressure_drops"] - st_before_cold["backpressure_drops"]) == 0
            and st_after_cold["leaked_buffers"] == 0
            and (st_after_cold["store_write_bytes"] - st_before_cold["store_write_bytes"]) > 0
            and out_cold.finish_stats is not None
            and out_cold.finish_stats["saved_tokens"] == expected_r
        )
        checks.append(
            _make_check(
                "E2E-COLD-WRITE",
                priority="P0",
                status="PASS" if cold_ok else "FAIL",
                expected=f"saved_tokens={expected_r}, pending=0, drops=0, leaked=0, store_write_bytes>0",
                actual=(
                    f"saved_tokens={out_cold.finish_stats['saved_tokens'] if out_cold.finish_stats else -1}, "
                    f"pending={st_after_cold['pending_writes']}, drops={st_after_cold['backpressure_drops']}, "
                    f"leaked={st_after_cold['leaked_buffers']}, write_bytes={st_after_cold['store_write_bytes']}"
                ),
            )
        )

        # 2. Warm read (L1 hit window delta — exact integer >= 99% check, H9)
        st_before_warm = conn1.stats()
        out_warm = loop1.submit_sync(NormalServingRequest("e2e-warm", prompt_ab, sampling_params=sampling))
        st_after_warm = conn1.stats()
        d_hit_tokens = st_after_warm["hit_tokens"] - st_before_warm["hit_tokens"]
        d_hit_reqs = st_after_warm["hit_requests"] - st_before_warm["hit_requests"]
        d_h2d = st_after_warm["h2d_bytes"] - st_before_warm["h2d_bytes"]
        d_l1_tokens = st_after_warm["l1_hit_tokens"] - st_before_warm["l1_hit_tokens"]
        warm_ok = (
            out_warm.prepare_result is not None
            and out_warm.finish_stats is not None
            and d_hit_tokens * 100 >= 99 * expected_r
            and d_hit_reqs == 1
            and out_warm.prepare_result.state_restored is True
            and out_warm.finish_stats["state_restored"] is True
            and out_warm.finish_stats["state_restored_tokens"] == expected_r
            and d_h2d == expected_l2_bytes
            and d_l1_tokens == expected_r
            and st_after_warm["leaked_buffers"] == 0
        )
        checks.append(
            _make_check(
                "E2E-WARM-READ-L1",
                priority="P0",
                status="PASS" if warm_ok else "FAIL",
                expected=f"hit_tokens*100>=99*{expected_r}, delta_hit_reqs=1, state_restored=True, delta_h2d={expected_l2_bytes}",
                actual=(
                    f"delta_hit_tokens={d_hit_tokens}, delta_hit_reqs={d_hit_reqs}, "
                    f"state_restored={out_warm.finish_stats['state_restored'] if out_warm.finish_stats else False}, "
                    f"delta_h2d={d_h2d}, delta_l1_tokens={d_l1_tokens}"
                ),
            )
        )

        # 2b. Warm read with explicit bypass_l1=True (FR-07.4 / H9: verifies L2 store_read_bytes & h2d_bytes)
        conn1.config.bypass_l1 = True
        st_before_l2w = conn1.stats()
        out_warm_l2 = loop1.submit_sync(NormalServingRequest("e2e-warm-l2", prompt_ab, sampling_params=sampling))
        st_after_l2w = conn1.stats()
        conn1.config.bypass_l1 = False
        d_l2_hit = st_after_l2w["hit_tokens"] - st_before_l2w["hit_tokens"]
        d_l2_read_w = st_after_l2w["store_read_bytes"] - st_before_l2w["store_read_bytes"]
        d_l2_h2d_w = st_after_l2w["h2d_bytes"] - st_before_l2w["h2d_bytes"]
        d_l2_tier_toks = st_after_l2w["l2_hit_tokens"] - st_before_l2w["l2_hit_tokens"]
        warm_l2_ok = (
            out_warm_l2.prepare_result is not None
            and d_l2_hit * 100 >= 99 * expected_r
            and d_l2_read_w == expected_l2_bytes
            and d_l2_h2d_w == expected_l2_bytes
            and d_l2_tier_toks == expected_r
            and out_warm_l2.output_token_sha256 == out_base_ab.output_token_sha256
        )
        checks.append(
            _make_check(
                "E2E-WARM-READ-L2-BYPASS",
                priority="P0",
                status="PASS" if warm_l2_ok else "FAIL",
                expected=f"bypass_l1=True: delta_hit*100>=99*{expected_r}, delta_store_read={expected_l2_bytes}, delta_h2d={expected_l2_bytes}",
                actual=(
                    f"delta_hit={d_l2_hit}, delta_store_read={d_l2_read_w}, "
                    f"delta_h2d={d_l2_h2d_w}, delta_l2_hit_tokens={d_l2_tier_toks}"
                ),
            )
        )

        # 3. Suffix switch (A+B -> A+C hits |A| = 256)
        out_switch = loop1.submit_sync(
            NormalServingRequest("e2e-suffix-switch", prompt_ac, sampling_params=sampling),
            wait_writes_on_finish=True,
        )
        switch_ok = (
            out_switch.prepare_result is not None
            and out_switch.prepare_result.restorable_tokens == len(prefix_a)
            and out_switch.prepare_result.resumed_tokens == len(prefix_a)
            and out_switch.prepare_result.state_restored is True
            and out_switch.output_token_sha256 == out_base_ac.output_token_sha256
        )
        checks.append(
            _make_check(
                "E2E-SUFFIX-SWITCH",
                priority="P0",
                status="PASS" if switch_ok else "FAIL",
                expected=f"R={len(prefix_a)}, state_restored=True, deterministic sha256 match",
                actual=(
                    f"R={out_switch.prepare_result.resumed_tokens if out_switch.prepare_result else -1}, "
                    f"state_restored={out_switch.prepare_result.state_restored if out_switch.prepare_result else False}, "
                    f"sha_match={out_switch.output_token_sha256 == out_base_ac.output_token_sha256}"
                ),
            )
        )
        loop1.close()

        # 4. Restart recovery with bypass_l1=True (proves L2 POSIX persistence & recovery)
        cfg2 = make_local_mock_config(store_dir, model_root=model_dir, snapshot_interval_tokens=256, bypass_l1=True)
        conn2 = DeepInferConnector(cfg2)
        loop2 = NormalEngineLoop(prefix_cache=conn2, cache_config=ccfg, max_num_batched_tokens=256)

        st_before_rst = conn2.stats()
        out_restart = loop2.submit_sync(NormalServingRequest("e2e-restart", prompt_ab, sampling_params=sampling))
        st_after_rst = conn2.stats()
        d_l2_read = st_after_rst["store_read_bytes"] - st_before_rst["store_read_bytes"]
        d_state_read = st_after_rst["state_read_bytes"] - st_before_rst["state_read_bytes"]
        restart_ok = (
            out_restart.prepare_result is not None
            and out_restart.prepare_result.resumed_tokens == expected_r
            and out_restart.prepare_result.state_restored is True
            and d_l2_read == expected_l2_bytes
            and d_state_read == ccfg.bytes_of_state_per_seqs
        )
        checks.append(
            _make_check(
                "E2E-RESTART-L2-RECOVERY",
                priority="P0",
                status="PASS" if restart_ok else "FAIL",
                expected=f"R={expected_r}, state_restored=True, delta_store_read_bytes={expected_l2_bytes}",
                actual=(
                    f"R={out_restart.prepare_result.resumed_tokens if out_restart.prepare_result else -1}, "
                    f"delta_store_read_bytes={d_l2_read}, delta_state_read_bytes={d_state_read}"
                ),
            )
        )

        # 5. Determinism across prefix_cache=None, cold, warm, warm_l2, restart
        shas = {
            "baseline_none": out_base_ab.output_token_sha256,
            "cold": out_cold.output_token_sha256,
            "warm": out_warm.output_token_sha256,
            "warm_l2": out_warm_l2.output_token_sha256,
            "restart": out_restart.output_token_sha256,
        }
        det_ok = len(set(shas.values())) == 1
        checks.append(
            _make_check(
                "E2E-DETERMINISM",
                priority="P0",
                status="PASS" if det_ok else "FAIL",
                expected="identical output_token_sha256 across none/cold/warm/warm_l2/restart",
                actual=f"unique_hashes={len(set(shas.values()))}, sha256={out_base_ab.output_token_sha256[:16]}...",
            )
        )

        # 6a. Fault injection: bad State@512 -> fallback to R=256, exact L2 read bytes (4*256 + 64 bad + 64 good = 1152) (H10)
        ns2 = conn2._compute_ns("tenant-a")
        posix2 = conn2.backend.l2 if isinstance(conn2.backend, TieredBackend) else conn2.backend
        assert isinstance(posix2, PosixBlockStore)
        chain_ab = compute_prefix_chain(prompt_ab[:512], namespace=ns2, tenant_id="tenant-a", stride=128)
        k_512 = chain_ab[3][0]
        snap512 = json.loads((posix2.namespace_dir(ns2) / "snapshots" / k_512).read_text(encoding="utf-8"))
        st512_path = posix2.namespace_dir(ns2) / snap512["state"]["file"]
        b_st = bytearray(st512_path.read_bytes())
        b_st[0] ^= 0xFF
        st512_path.write_bytes(bytes(b_st))

        st_before_bs = conn2.stats()
        out_bad_state = loop2.submit_sync(NormalServingRequest("e2e-bad-state", prompt_ab, sampling_params=sampling))
        st_after_bs = conn2.stats()
        d_bs_read = st_after_bs["store_read_bytes"] - st_before_bs["store_read_bytes"]
        d_bs_state_read = st_after_bs["state_read_bytes"] - st_before_bs["state_read_bytes"]
        bad_state_ok = (
            out_bad_state.prepare_result is not None
            and out_bad_state.prepare_result.kv_matched_tokens == 512
            and out_bad_state.prepare_result.restorable_tokens == 256
            and out_bad_state.prepare_result.degraded is True
            and st_after_bs["state_checksum_errors"] >= 1
            and d_bs_read == 4 * ccfg.bytes_per_block + 2 * ccfg.bytes_of_state_per_seqs
            and d_bs_state_read == 2 * ccfg.bytes_of_state_per_seqs
            and out_bad_state.output_token_sha256 == out_base_ab.output_token_sha256
        )
        checks.append(
            _make_check(
                "E2E-FAULT-BAD-STATE",
                priority="P0",
                status="PASS" if bad_state_ok else "FAIL",
                expected="kv_matched=512, R=256, state_checksum_errors>=1, delta_store_read=1152, delta_state_read=128, sha_match=True",
                actual=(
                    f"kv_matched={out_bad_state.prepare_result.kv_matched_tokens if out_bad_state.prepare_result else -1}, "
                    f"R={out_bad_state.prepare_result.resumed_tokens if out_bad_state.prepare_result else -1}, "
                    f"delta_store_read={d_bs_read}, delta_state_read={d_bs_state_read}, "
                    f"sha_match={out_bad_state.output_token_sha256 == out_base_ab.output_token_sha256}"
                ),
            )
        )

        # 6b. Fault injection: matched > R (KV-only tail blocks after 256)
        store_kv_only = tmp / "store_kv_only"
        cfg_kvo = make_local_mock_config(store_kv_only, model_root=model_dir, snapshot_interval_tokens=256)
        conn_kvo = DeepInferConnector(cfg_kvo)
        loop_kvo = NormalEngineLoop(prefix_cache=conn_kvo, cache_config=ccfg, max_num_batched_tokens=256)
        ns_kvo = conn_kvo._compute_ns("tenant-a")
        posix_kvo = conn_kvo.backend.l2 if isinstance(conn_kvo.backend, TieredBackend) else conn_kvo.backend
        assert isinstance(posix_kvo, PosixBlockStore)
        ch_kvo = compute_prefix_chain(prompt_ab[:512], namespace=ns_kvo, tenant_id="tenant-a", stride=128)
        pk, ph = "", root_parent_chain_hash(ns_kvo)
        for idx, (k, p_h) in enumerate(ch_kvo):
            prefix_slice = prompt_ab[: (idx + 1) * 128]
            _, ent, _ = posix_kvo.put_block(
                namespace=ns_kvo,
                tenant_id="tenant-a",
                key=k,
                block_index=idx,
                prefix_hash=p_h,
                parent_key=pk,
                parent_chain_hash=ph,
                kv_bytes=loop_kvo.engine.cache_engine.compute_block_bytes(prefix_slice),
            )
            assert ent is not None
            pk, ph = k, ent["chain_hash"]
            if idx == 1:  # snapshot at 256 only; blocks 2 & 3 are KV-only tail!
                posix_kvo.put_snapshot(
                    namespace=ns_kvo,
                    tenant_id="tenant-a",
                    key=k,
                    snapshot_boundary=256,
                    kv_chain_hash=ent["chain_hash"],
                    state_bytes=loop_kvo.engine.cache_engine.compute_state_bytes(prefix_slice),
                )
        out_kvo = loop_kvo.submit_sync(NormalServingRequest("e2e-kv-tail", prompt_ab, sampling_params=sampling))
        kvo_ok = (
            out_kvo.prepare_result is not None
            and out_kvo.prepare_result.kv_matched_tokens == 512
            and out_kvo.prepare_result.restorable_tokens == 256
            and out_kvo.prepare_result.resumed_tokens == 256
            and out_kvo.prepare_result.degraded is True
            and out_kvo.output_token_sha256 == out_base_ab.output_token_sha256
        )
        checks.append(
            _make_check(
                "E2E-FAULT-MATCHED-GT-R",
                priority="P0",
                status="PASS" if kvo_ok else "FAIL",
                expected="kv_matched=512 > R=256, degraded=True, sha_match=True",
                actual=(
                    f"kv_matched={out_kvo.prepare_result.kv_matched_tokens if out_kvo.prepare_result else -1}, "
                    f"R={out_kvo.prepare_result.resumed_tokens if out_kvo.prepare_result else -1}, "
                    f"degraded={out_kvo.prepare_result.degraded if out_kvo.prepare_result else False}, "
                    f"sha_match={out_kvo.output_token_sha256 == out_base_ab.output_token_sha256}"
                ),
            )
        )

        # 6c. Fault injection: bad KV block 0 -> quarantine + fallback to R=0 + L2 read bytes accounted
        idx0 = json.loads((posix_kvo.namespace_dir(ns_kvo) / "index" / ch_kvo[0][0]).read_text(encoding="utf-8"))
        kv0_path = posix_kvo.namespace_dir(ns_kvo) / idx0["kv"]["file"]
        kv0_raw = bytearray(kv0_path.read_bytes())
        kv0_raw[0] ^= 0xFF
        kv0_path.write_bytes(bytes(kv0_raw))
        conn_kvo.clear_l1()

        st_before_bkv = conn_kvo.stats()
        out_bad_kv = loop_kvo.submit_sync(NormalServingRequest("e2e-bad-kv", prompt_ab, sampling_params=sampling))
        st_after_bkv = conn_kvo.stats()
        d_bkv_read = st_after_bkv["store_read_bytes"] - st_before_bkv["store_read_bytes"]
        bad_kv_ok = (
            out_bad_kv.prepare_result is not None
            and out_bad_kv.prepare_result.resumed_tokens == 0
            and out_bad_kv.prepare_result.degraded is True
            and st_after_bkv["checksum_errors"] >= 1
            and d_bkv_read == ccfg.bytes_per_block
            and out_bad_kv.output_token_sha256 == out_base_ab.output_token_sha256
        )
        checks.append(
            _make_check(
                "E2E-FAULT-BAD-KV",
                priority="P0",
                status="PASS" if bad_kv_ok else "FAIL",
                expected=f"R=0, degraded=True, checksum_errors>=1, delta_store_read={ccfg.bytes_per_block}, sha_match=True",
                actual=(
                    f"R={out_bad_kv.prepare_result.resumed_tokens if out_bad_kv.prepare_result else -1}, "
                    f"checksum_errors={st_after_bkv['checksum_errors']}, delta_store_read={d_bkv_read}, "
                    f"sha_match={out_bad_kv.output_token_sha256 == out_base_ab.output_token_sha256}"
                ),
            )
        )
        loop_kvo.close()

        # 6d. Fault injection: read timeout -> fallback to R=0, load_timeouts>=1, pre-timeout L2 bytes accounted (H10)
        cfg_to = make_local_mock_config(store_dir, model_root=model_dir, timeout_ms=10, bypass_l1=True)
        conn_to = DeepInferConnector(cfg_to, read_delay_s=0.05)
        loop_to = NormalEngineLoop(prefix_cache=conn_to, cache_config=ccfg, max_num_batched_tokens=256)
        out_to = loop_to.submit_sync(NormalServingRequest("e2e-read-timeout", prompt_ab, sampling_params=sampling))
        st_to = conn_to.stats()
        to_ok = (
            out_to.prepare_result is not None
            and out_to.prepare_result.resumed_tokens == 0
            and out_to.prepare_result.degraded is True
            and st_to["load_timeouts"] >= 1
            and st_to["store_read_bytes"] >= ccfg.bytes_per_block
            and out_to.output_token_sha256 == out_base_ab.output_token_sha256
        )
        checks.append(
            _make_check(
                "E2E-FAULT-READ-TIMEOUT",
                priority="P0",
                status="PASS" if to_ok else "FAIL",
                expected=f"R=0, degraded=True, load_timeouts>=1, store_read_bytes>={ccfg.bytes_per_block}, sha_match=True",
                actual=(
                    f"R={out_to.prepare_result.resumed_tokens if out_to.prepare_result else -1}, "
                    f"load_timeouts={st_to['load_timeouts']}, store_read_bytes={st_to['store_read_bytes']}, "
                    f"sha_match={out_to.output_token_sha256 == out_base_ab.output_token_sha256}"
                ),
            )
        )
        loop_to.close()

        # Save sample Prometheus export before closing conn2
        prom_text = conn2.render_prometheus()
        details["prometheus_lines"] = len(prom_text.splitlines())
        if reports_dir is not None:
            reports_dir.mkdir(parents=True, exist_ok=True)
            (reports_dir / "prometheus_sample.txt").write_text(prom_text, encoding="utf-8")
        loop2.close()

        # 7. P1-ext: ZOS decode mock
        cfg_zos_lag = make_local_mock_config(tmp / "store_zos_lag", model_root=model_dir)
        conn_zos_lag = DeepInferConnector(cfg_zos_lag)
        loop_zos_lag = NormalEngineLoop(prefix_cache=conn_zos_lag, cache_config=ccfg, enable_zos_decode=True, zos_lag=True)
        out_zos_lag = loop_zos_lag.submit_sync(
            NormalServingRequest("zos-lag", list(range(1, 251)), sampling_params=MockSamplingParams(max_tokens=20, temperature=0.0, seq_seed=1)),
            wait_writes_on_finish=True,
        )
        cfg_zos_ok = make_local_mock_config(tmp / "store_zos_ok", model_root=model_dir)
        conn_zos_ok = DeepInferConnector(cfg_zos_ok)
        loop_zos_ok = NormalEngineLoop(prefix_cache=conn_zos_ok, cache_config=ccfg, enable_zos_decode=True, zos_lag=False)
        out_zos_ok = loop_zos_ok.submit_sync(
            NormalServingRequest("zos-ok", list(range(5001, 5251)), sampling_params=MockSamplingParams(max_tokens=20, temperature=0.0, seq_seed=1)),
            wait_writes_on_finish=True,
        )
        zos_pass = (
            out_zos_lag.finish_stats is not None
            and out_zos_lag.finish_stats["decode_checkpoints"] == 0
            and out_zos_ok.finish_stats is not None
            and out_zos_ok.finish_stats["decode_checkpoints"] >= 1
            and conn_zos_lag.stats()["leaked_buffers"] == 0
            and conn_zos_ok.stats()["leaked_buffers"] == 0
        )
        checks.append(
            _make_check(
                "P1EXT-ZOS-DECODE-MOCK",
                priority="P1-ext",
                status="PASS" if zos_pass else "FAIL",
                expected="zos_lag=True -> 0 checkpoints; zos_lag=False -> >=1 checkpoint; leaked=0",
                actual=(
                    f"lag_ckpts={out_zos_lag.finish_stats['decode_checkpoints'] if out_zos_lag.finish_stats else -1}, "
                    f"ok_ckpts={out_zos_ok.finish_stats['decode_checkpoints'] if out_zos_ok.finish_stats else -1}"
                ),
            )
        )
        loop_zos_lag.close()
        loop_zos_ok.close()

    # 8. P1-ext: real xxh3_64 execution / Fail-Closed verification (M6)
    try:
        tag_xxh = compute_checksum(b"123456789", "xxh3_64")
        xxh_ok = tag_xxh.startswith("xxh3_64:") and len(tag_xxh) == len("xxh3_64:") + 16 and verify_checksum(b"123456789", "xxh3_64", tag_xxh)
        checks.append(
            _make_check(
                "P1EXT-XXH3-64",
                priority="P1-ext",
                status="PASS" if xxh_ok else "FAIL",
                expected="xxh3_64 tag computed and verified",
                actual=f"tag={tag_xxh}",
            )
        )
    except SpiError as exc:
        gate_ok = exc.code == ERR_CHECKSUM_ALGO_UNSUPPORTED
        checks.append(
            _make_check(
                "P1EXT-XXH3-64",
                priority="P1-ext",
                status="SKIP" if gate_ok else "FAIL",
                expected="xxh3_64 verified if xxhash installed; else raises CHECKSUM_ALGO_UNSUPPORTED and allowed P1-ext SKIP",
                actual=f"raised {exc.code} (verified live)" if gate_ok else f"unexpected error {exc.code}",
                reason="optional xxhash wheel not installed; live CHECKSUM_ALGO_UNSUPPORTED verified" if gate_ok else None,
                allowed_skip_ref="p1ext:xxh3_64" if gate_ok else None,
            )
        )

    # 9. Platform-specific POSIX capability probes (real probes on POSIX, allowed SKIP on Windows)
    checks.extend(_probe_posix_capabilities())

    return checks, details


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1 local CPU E2E validation.")
    parser.add_argument(
        "--status-out",
        type=str,
        default=str(Path(__file__).resolve().parent / "reports" / "status.json"),
        help="Path to write Appendix F status.json",
    )
    args = parser.parse_args(argv)

    out_path = Path(args.status_out)
    checks, _ = run_e2e_validation(reports_dir=out_path.parent)
    status = build_status_json(checks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for c in checks:
        tag = f"{c['priority']:6s} [{c['status']:4s}]"
        extra = f" ({c['allowed_skip_ref']})" if c.get("allowed_skip_ref") else ""
        print(f"  {tag} {c['id']}: {c['actual']}{extra}")
    print(f"Summary: {status['summary']} | p1_ext={status['p1_ext_status']} | exit_code={status['exit_code']}")
    print(f"Wrote: {out_path}")
    return int(status["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
