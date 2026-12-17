"""Validate all 5 UCM profiles + 5 DeepInfer profiles + C.1 ownership isolation (U-P1-01 / D-P1-01)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from _bootstrap import ensure_paths

UCM_ROOT, DEEP_ROOT = ensure_paths()

from deepinfer.serving.kv_transfer import (  # noqa: E402
    VALID_PROFILES as DEEP_PROFILES,
    load_deepinfer_serving_config,
    validate_deepinfer_serving_config,
)
from deepinfer.serving.spi import (  # noqa: E402
    ERR_UNKNOWN_CONFIG_KEY as DEEP_ERR_UNKNOWN_CONFIG_KEY,
    SpiError as DeepSpiError,
)
from ucm.integration.deepinfer.spi import (  # noqa: E402
    ERR_ALLOW_PLAINTEXT_BLOCKED,
    ERR_UNKNOWN_CONFIG_KEY,
    SpiError,
)
from ucm.integration.deepinfer.ucm_config import (  # noqa: E402
    VALID_PROFILES as UCM_PROFILES,
    load_ucm_config,
    validate_ucm_config,
)


def validate_all_profiles(
    *,
    ucm_profiles_dir: Path | None = None,
    deep_profiles_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate all 5 UCM profiles, all 5 DeepInfer profiles, and key ownership boundaries."""
    ucm_dir = ucm_profiles_dir or (UCM_ROOT / "configs" / "profiles")
    deep_dir = deep_profiles_dir or (DEEP_ROOT / "configs" / "profiles")

    report: dict[str, Any] = {
        "ucm_profiles": {},
        "deepinfer_profiles": {},
        "ownership_checks": {},
        "ok": True,
    }

    # 1. All 5 UCM profiles (static schema validation + prod runtime allow_plaintext gate check)
    for prof in sorted(UCM_PROFILES):
        p = ucm_dir / f"{prof}.yaml"
        if not p.is_file():
            report["ucm_profiles"][prof] = {"status": "FAIL", "detail": f"missing file: {p}"}
            report["ok"] = False
            continue
        try:
            cfg = load_ucm_config(config_path=p, env={}, runtime_check=False)
            assert cfg.profile == prof, f"profile mismatch: {cfg.profile} != {prof}"
            runtime_note = "static_ok"
            if not cfg.allow_plaintext:
                # Runtime gate must Fail-Closed in Phase 1 when allow_plaintext=false
                try:
                    load_ucm_config(config_path=p, env={}, runtime_check=True)
                    raise AssertionError("Expected ALLOW_PLAINTEXT_BLOCKED for allow_plaintext=false")
                except SpiError as exc:
                    assert exc.code == ERR_ALLOW_PLAINTEXT_BLOCKED, f"unexpected code {exc.code}"
                    runtime_note = "static_ok_runtime_fail_closed_verified"
            report["ucm_profiles"][prof] = {
                "status": "PASS",
                "backend_type": cfg.backend_type,
                "allow_plaintext": cfg.allow_plaintext,
                "checksum": cfg.block_checksum_algo,
                "note": runtime_note,
            }
        except Exception as exc:
            report["ucm_profiles"][prof] = {"status": "FAIL", "detail": str(exc)}
            report["ok"] = False

    # 2. All 5 DeepInfer profiles
    for prof in sorted(DEEP_PROFILES):
        p = deep_dir / f"{prof}.yaml"
        if not p.is_file():
            report["deepinfer_profiles"][prof] = {"status": "FAIL", "detail": f"missing file: {p}"}
            report["ok"] = False
            continue
        try:
            cfg = load_deepinfer_serving_config(config_path=p, env={})
            assert cfg.profile == prof, f"profile mismatch: {cfg.profile} != {prof}"
            report["deepinfer_profiles"][prof] = {
                "status": "PASS",
                "mode": cfg.mode,
                "role": cfg.role,
                "required": cfg.kv_transfer_config.required,
                "ucm_profile": cfg.kv_transfer_config.ucm_profile,
            }
        except Exception as exc:
            report["deepinfer_profiles"][prof] = {"status": "FAIL", "detail": str(exc)}
            report["ok"] = False

    # 3. Ownership isolation checks (Appendix C.1)
    for forbidden_key in ("required", "mode", "role", "security", "allow_untrusted_tenant_header", "capacity_gb"):
        try:
            validate_ucm_config({"profile": "local-mock", "allow_plaintext": True, forbidden_key: True})
            report["ownership_checks"][f"ucm_rejects_{forbidden_key}"] = {
                "status": "FAIL",
                "detail": "UCM accepted DeepInfer-owned key",
            }
            report["ok"] = False
        except SpiError as exc:
            ok = exc.code == ERR_UNKNOWN_CONFIG_KEY
            report["ownership_checks"][f"ucm_rejects_{forbidden_key}"] = {
                "status": "PASS" if ok else "FAIL",
                "code": exc.code,
            }
            if not ok:
                report["ok"] = False

    # DeepInfer accepts its own keys and rejects UCM-owned keys
    for ucm_key in ("block_checksum_algo", "snapshot_interval_tokens", "backend_type"):
        try:
            validate_deepinfer_serving_config({"profile": "local-mock", ucm_key: "x"})
            report["ownership_checks"][f"deepinfer_rejects_{ucm_key}"] = {
                "status": "FAIL",
                "detail": "DeepInfer accepted UCM-owned key",
            }
            report["ok"] = False
        except DeepSpiError as exc:
            ok = exc.code == DEEP_ERR_UNKNOWN_CONFIG_KEY
            report["ownership_checks"][f"deepinfer_rejects_{ucm_key}"] = {
                "status": "PASS" if ok else "FAIL",
                "code": exc.code,
            }
            if not ok:
                report["ok"] = False

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate UCM and DeepInfer Phase 1 profile configs.")
    parser.add_argument("--ucm-config", type=str, default=None, help="Validate a single UCM YAML config file.")
    parser.add_argument("--deepinfer-config", type=str, default=None, help="Validate a single DeepInfer YAML config file.")
    parser.add_argument("--runtime-check", action="store_true", help="Enable Phase 1 runtime gates for --ucm-config.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    args = parser.parse_args(argv)

    if args.ucm_config:
        cfg = load_ucm_config(config_path=args.ucm_config, runtime_check=args.runtime_check)
        print(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.deepinfer_config:
        cfg = load_deepinfer_serving_config(config_path=args.deepinfer_config)
        print(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))
        return 0

    report = validate_all_profiles()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("UCM profiles:")
        for k, v in report["ucm_profiles"].items():
            print(f"  [{v['status']}] {k}: {v.get('note', v.get('detail', ''))}")
        print("DeepInfer profiles:")
        for k, v in report["deepinfer_profiles"].items():
            print(f"  [{v['status']}] {k}: mode={v.get('mode')} role={v.get('role')} required={v.get('required')}")
        print("Ownership checks:")
        for k, v in report["ownership_checks"].items():
            print(f"  [{v['status']}] {k} ({v.get('code', v.get('detail', ''))})")
        print(f"OVERALL: {'PASS' if report['ok'] else 'FAIL'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
