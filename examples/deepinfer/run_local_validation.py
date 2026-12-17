"""Unified Phase 1 local validation runner producing aggregated Appendix F `status.json`."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from _bootstrap import ensure_paths

UCM_ROOT, DEEP_ROOT = ensure_paths()
EXAMPLES_DIR = Path(__file__).resolve().parent

from config_validator import validate_all_profiles  # noqa: E402
from probe_store import run_all_probes  # noqa: E402
from validate_local import _make_check, build_status_json, run_e2e_validation  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full DeepInfer x UCM Phase 1 local validation suite.")
    parser.add_argument(
        "--reports-dir",
        type=str,
        default=str(EXAMPLES_DIR / "reports"),
        help="Directory for logs and status.json.",
    )
    args = parser.parse_args(argv)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, Any]] = []
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(UCM_ROOT), str(DEEP_ROOT)])
    env["DEEPINFER_BATCH_INVARIANT"] = "1"
    env["DEEPINFER_ENABLE_MTP_VARLEN"] = "0"

    # 1. Clean subprocess smoke import
    smoke_cmd = [
        sys.executable,
        "-c",
        "import ucm, ucm.integration.deepinfer, deepinfer, deepinfer.serving; print('SMOKE_OK')",
    ]
    smoke = subprocess.run(smoke_cmd, env=env, capture_output=True, text=True, timeout=30)
    checks.append(
        _make_check(
            "U-P1-00-SMOKE-IMPORT",
            priority="P0",
            status="PASS" if (smoke.returncode == 0 and "SMOKE_OK" in smoke.stdout) else "FAIL",
            expected="clean import of ucm, ucm.integration.deepinfer, deepinfer, deepinfer.serving",
            actual="SMOKE_OK" if smoke.returncode == 0 else f"rc={smoke.returncode}: {smoke.stderr.strip()}",
            evidence="subprocess smoke import",
        )
    )

    # 2. Config & profile validation (5 UCM + 5 DeepInfer + ownership)
    cfg_rep = validate_all_profiles()
    (reports_dir / "config_validator.json").write_text(json.dumps(cfg_rep, indent=2, ensure_ascii=False), encoding="utf-8")
    checks.append(
        _make_check(
            "U-P1-01-CONFIG-PROFILES",
            priority="P0",
            status="PASS" if cfg_rep["ok"] else "FAIL",
            expected="all 5 UCM + 5 DeepInfer profiles & ownership isolation pass",
            actual=f"ucm={len(cfg_rep['ucm_profiles'])}, deepinfer={len(cfg_rep['deepinfer_profiles'])}, ok={cfg_rep['ok']}",
            evidence=str(reports_dir / "config_validator.json"),
        )
    )

    # 3. Pytest unit + contract suite
    pytest_log = reports_dir / "pytest.log"
    pt = subprocess.run(
        [sys.executable, "-m", "pytest", str(EXAMPLES_DIR), "-v"],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    pytest_log.write_text(pt.stdout + "\n" + pt.stderr, encoding="utf-8")
    summary_line = next((ln.strip() for ln in reversed(pt.stdout.splitlines()) if "passed" in ln or "failed" in ln), f"rc={pt.returncode}")
    checks.append(
        _make_check(
            "U-P1-PYTEST-SUITE",
            priority="P0",
            status="PASS" if pt.returncode == 0 else "FAIL",
            expected="all pytest unit & dual-repo SPI contract tests pass",
            actual=summary_line,
            evidence=str(pytest_log),
        )
    )

    # 4. Multiprocess concurrent write + crash-injection probe
    probe_rep = run_all_probes()
    (reports_dir / "probe_store.json").write_text(json.dumps(probe_rep, indent=2, ensure_ascii=False), encoding="utf-8")
    ci = probe_rep["crash_injection"]
    checks.append(
        _make_check(
            "U-P1-05-06-STORE-PROBE",
            priority="P0",
            status="PASS" if probe_rep["ok"] else "FAIL",
            expected="multiprocess concurrent write & all supported os._exit(9) crash points recover cleanly (dir_fsync tracked separately on Windows)",
            actual=(
                f"concurrent={probe_rep['concurrent_write']['status']}, "
                f"crash={ci['status']} (executed={ci['executed_points']}/{ci['total_points']}, "
                f"dir_fsync_skipped={ci['skipped_points']})"
            ),
            evidence="reports/probe_store.json",
        )
    )

    # 5. Local E2E validation (Normal loop + fault injection + P1-ext + platform checks)
    e2e_checks, _ = run_e2e_validation(reports_dir=reports_dir)
    checks.extend(e2e_checks)

    # 6. Build & write final Appendix F status.json
    status = build_status_json(checks)
    status_path = reports_dir / "status.json"
    status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== DeepInfer x UCM Phase 1 Local Validation ===")
    for c in checks:
        extra = f" ({c['allowed_skip_ref']})" if c.get("allowed_skip_ref") else ""
        print(f"  {c['priority']:6s} [{c['status']:4s}] {c['id']}: {c['actual']}{extra}")
    print(f"\nSummary: {status['summary']}")
    print(f"p1_ext_status: {status['p1_ext_status']} | exit_code: {status['exit_code']}")
    print(f"Status report: {status_path}")
    return int(status["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
