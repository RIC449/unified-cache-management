"""Configuration, profile, Fail-Closed gate, and ownership tests (U-P1-01 & D-P1-01)."""

from __future__ import annotations

from pathlib import Path

import pytest

from _bootstrap import ensure_paths

UCM_ROOT, DEEP_ROOT = ensure_paths()

from deepinfer.serving.kv_transfer import (  # noqa: E402
    VALID_PROFILES as DEEP_PROFILES,
    load_deepinfer_serving_config,
    validate_deepinfer_serving_config,
)
from deepinfer.serving.spi import SpiError as DeepSpiError  # noqa: E402
from ucm.integration.deepinfer.spi import (  # noqa: E402
    ERR_ALLOW_PLAINTEXT_BLOCKED,
    ERR_CHECKSUM_ALGO_UNSUPPORTED,
    ERR_INVALID_CONFIG,
    ERR_SPI_VERSION_MISMATCH,
    ERR_UNKNOWN_CONFIG_KEY,
    SpiError,
)
from ucm.integration.deepinfer.ucm_config import (  # noqa: E402
    VALID_PROFILES as UCM_PROFILES,
    load_ucm_config,
    resolve_model_root,
    validate_ucm_config,
)


def test_all_5_ucm_profiles_static_valid() -> None:
    pdir = UCM_ROOT / "configs" / "profiles"
    for prof in UCM_PROFILES:
        cfg = load_ucm_config(config_path=pdir / f"{prof}.yaml", env={}, runtime_check=False)
        assert cfg.profile == prof
        assert cfg.stride == 128


def test_all_5_deepinfer_profiles_valid() -> None:
    pdir = DEEP_ROOT / "configs" / "profiles"
    for prof in DEEP_PROFILES:
        cfg = load_deepinfer_serving_config(config_path=pdir / f"{prof}.yaml", env={})
        assert cfg.profile == prof
        if prof == "prod-pd":
            assert cfg.mode == "pd"
        else:
            assert cfg.mode == "normal"


def test_ucm_rejects_deepinfer_owned_and_unknown_keys() -> None:
    for key in (
        "required",
        "UCM_REQUIRED",
        "mode",
        "role",
        "security",
        "allow_untrusted_tenant_header",
        "allow_custom_connector",
        "capacity_gb",
        "totally_unknown_field",
    ):
        with pytest.raises(SpiError) as ei:
            validate_ucm_config({"profile": "local-mock", "allow_plaintext": True, key: True})
        assert ei.value.code == ERR_UNKNOWN_CONFIG_KEY


def test_deepinfer_rejects_ucm_owned_keys() -> None:
    for key in ("block_checksum_algo", "snapshot_interval_tokens", "backend_type", "unknown_xyz"):
        with pytest.raises(DeepSpiError) as ei:
            validate_deepinfer_serving_config({"profile": "local-mock", key: "x"})
        assert ei.value.code == ERR_UNKNOWN_CONFIG_KEY


def test_enum_and_alignment_validations() -> None:
    # posix_io_engine only psync|aio (no io_uring)
    with pytest.raises(SpiError) as ei:
        validate_ucm_config({"profile": "local-mock", "allow_plaintext": True, "posix_io_engine": "io_uring"})
    assert ei.value.code == ERR_INVALID_CONFIG

    # aio requires io_direct=True
    with pytest.raises(SpiError) as ei:
        validate_ucm_config(
            {"profile": "local-mock", "allow_plaintext": True, "posix_io_engine": "aio", "io_direct": False}
        )
    assert ei.value.code == ERR_INVALID_CONFIG

    ok_aio = validate_ucm_config(
        {"profile": "local-mock", "allow_plaintext": True, "posix_io_engine": "aio", "io_direct": True}
    )
    assert ok_aio.posix_io_engine == "aio"

    # yoco only off|mask|compact
    with pytest.raises(SpiError) as ei:
        validate_ucm_config({"profile": "local-mock", "allow_plaintext": True, "yoco": "invalid"})
    assert ei.value.code == ERR_INVALID_CONFIG

    # snapshot_interval_tokens must be multiple of 128
    with pytest.raises(SpiError) as ei:
        validate_ucm_config({"profile": "local-mock", "allow_plaintext": True, "snapshot_interval_tokens": 100})
    assert ei.value.code == ERR_INVALID_CONFIG

    # recompute_window must be multiple of 128 when non-null
    with pytest.raises(SpiError) as ei:
        validate_ucm_config({"profile": "local-mock", "allow_plaintext": True, "recompute_window": 100})
    assert ei.value.code == ERR_INVALID_CONFIG

    ok_rw = validate_ucm_config({"profile": "local-mock", "allow_plaintext": True, "recompute_window": 256})
    assert ok_rw.recompute_window == 256

    # SPI version mismatch
    with pytest.raises(SpiError) as ei:
        validate_ucm_config({"profile": "local-mock", "allow_plaintext": True, "spi_version": "2.0"})
    assert ei.value.code == ERR_SPI_VERSION_MISMATCH


def test_allow_plaintext_and_prod_security_gates(tmp_path: Path) -> None:
    manifest_file = tmp_path / "WEIGHTS_MANIFEST.sha256"
    manifest_file.write_text("# empty\n", encoding="utf-8")
    prod_identity = {"model_id": "DeepSeek-V4.1-Flash", "dtype": "bfloat16", "revision": "prod-v1"}

    # allow_plaintext=false passes static validation, fails closed at runtime in Phase 1
    cfg = validate_ucm_config(
        {
            "profile": "prod-normal",
            **prod_identity,
            "allow_plaintext": False,
            "weights_manifest_path": str(manifest_file),
            "model_root": str(tmp_path),
        },
        runtime_check=False,
    )
    assert cfg.allow_plaintext is False
    with pytest.raises(SpiError) as ei:
        validate_ucm_config(
            {
                "profile": "prod-normal",
                **prod_identity,
                "allow_plaintext": False,
                "weights_manifest_path": str(manifest_file),
                "model_root": str(tmp_path),
            },
            runtime_check=True,
        )
    assert ei.value.code == ERR_ALLOW_PLAINTEXT_BLOCKED

    # prod-* allow_plaintext=true requires non-empty security_exception_id
    with pytest.raises(SpiError) as ei:
        validate_ucm_config(
            {
                "profile": "prod-normal",
                **prod_identity,
                "allow_plaintext": True,
                "security_exception_id": "",
                "weights_manifest_path": str(manifest_file),
            }
        )
    assert ei.value.code == ERR_ALLOW_PLAINTEXT_BLOCKED

    # With security_exception_id + valid manifest path, prod-normal passes static & runtime
    ok_prod = validate_ucm_config(
        {
            "profile": "prod-normal",
            **prod_identity,
            "allow_plaintext": True,
            "security_exception_id": "SEC-EX-2026-001",
            "root": str(tmp_path / "store"),
            "weights_manifest_path": str(manifest_file),
            "model_root": str(tmp_path),
        },
        runtime_check=True,
    )
    assert ok_prod.security_exception_id == "SEC-EX-2026-001"

    # prod-* bare filename weights_manifest_path without model_root must NOT scan CWD
    with pytest.raises(SpiError) as ei:
        validate_ucm_config(
            {
                "profile": "prod-normal",
                **prod_identity,
                "allow_plaintext": True,
                "security_exception_id": "SEC-EX-2026-001",
                "weights_manifest_path": "WEIGHTS_MANIFEST.sha256",
            },
            runtime_check=False,
        )
    assert ei.value.code == ERR_INVALID_CONFIG


def test_tenant_isolation_checksum_and_path_traversal() -> None:
    # tenant_isolation=false only allowed in local-mock
    ok_local = validate_ucm_config({"profile": "local-mock", "allow_plaintext": True, "tenant_isolation": False})
    assert ok_local.tenant_isolation is False
    with pytest.raises(SpiError) as ei:
        validate_ucm_config({"profile": "local-single-node", "allow_plaintext": True, "tenant_isolation": False})
    assert ei.value.code == ERR_INVALID_CONFIG

    # none checksum only allowed in local-mock / benchmark-parity
    ok_none = validate_ucm_config({"profile": "benchmark-parity", "allow_plaintext": True, "block_checksum_algo": "none"})
    assert ok_none.block_checksum_algo == "none"
    with pytest.raises(SpiError) as ei:
        validate_ucm_config({"profile": "prod-normal", "allow_plaintext": False, "block_checksum_algo": "none"})
    assert ei.value.code == ERR_INVALID_CONFIG

    # xxh3_64 static check passes, runtime raises CHECKSUM_ALGO_UNSUPPORTED if xxhash absent
    try:
        import xxhash  # type: ignore[import-not-found]  # noqa: F401
        has_xxhash = True
    except ImportError:
        has_xxhash = False
    if not has_xxhash:
        with pytest.raises(SpiError) as ei:
            validate_ucm_config(
                {"profile": "local-mock", "allow_plaintext": True, "block_checksum_algo": "xxh3_64"},
                runtime_check=True,
            )
        assert ei.value.code == ERR_CHECKSUM_ALGO_UNSUPPORTED

    # Path traversal rejected
    with pytest.raises(SpiError) as ei:
        validate_ucm_config({"profile": "local-mock", "allow_plaintext": True, "root": "../escape"})
    assert ei.value.code == ERR_INVALID_CONFIG


def test_cli_env_yaml_precedence_and_generic_env_ignored(tmp_path: Path) -> None:
    cfg_file = tmp_path / "ucm.yaml"
    cfg_file.write_text(
        "profile: local-mock\nallow_plaintext: true\nblock_checksum_algo: sha256\nsnapshot_interval_tokens: 256\n",
        encoding="utf-8",
    )
    # Generic UCM_* env vars MUST be ignored; DEEPINFER_UCM_* overrides YAML; CLI overrides env
    cfg = load_ucm_config(
        config_path=cfg_file,
        env={
            "UCM_BLOCK_CHECKSUM_ALGO": "none",
            "DEEPINFER_UCM_BLOCK_CHECKSUM_ALGO": "crc32c",
            "DEEPINFER_UCM_SNAPSHOT_INTERVAL_TOKENS": "512",
        },
        cli_overrides={"snapshot_interval_tokens": 1024},
        runtime_check=False,
    )
    assert cfg.block_checksum_algo == "crc32c"
    assert cfg.snapshot_interval_tokens == 1024


def test_deepinfer_security_and_required_conflict_gates() -> None:
    # prod-* rejects allow_untrusted_tenant_header=true
    with pytest.raises(DeepSpiError) as ei:
        validate_deepinfer_serving_config(
            {
                "profile": "prod-normal",
                "mode": "normal",
                "role": "normal",
                "security": {"allow_untrusted_tenant_header": True},
            },
            env={},
        )
    assert ei.value.code == ERR_INVALID_CONFIG

    # prod-* rejects allow_custom_connector=true
    with pytest.raises(DeepSpiError) as ei:
        validate_deepinfer_serving_config(
            {
                "profile": "prod-normal",
                "mode": "normal",
                "role": "normal",
                "security": {"allow_untrusted_tenant_header": False},
                "kv_transfer_config": {"allow_custom_connector": True},
            },
            env={},
        )
    assert ei.value.code == ERR_INVALID_CONFIG

    # Non-default connector without allow_custom_connector=true rejected
    with pytest.raises(DeepSpiError) as ei:
        validate_deepinfer_serving_config(
            {
                "profile": "local-mock",
                "kv_transfer_config": {
                    "connector_module_path": "evil.module",
                    "connector_class": "EvilConnector",
                    "allow_custom_connector": False,
                },
            },
            env={},
        )
    assert ei.value.code == ERR_INVALID_CONFIG

    # Conflict between kv_transfer_config.required and UCM_REQUIRED env fails closed
    with pytest.raises(DeepSpiError) as ei:
        validate_deepinfer_serving_config(
            {"profile": "local-mock", "kv_transfer_config": {"required": False}},
            env={"UCM_REQUIRED": "1"},
        )
    assert ei.value.code == ERR_INVALID_CONFIG

    # Matching UCM_REQUIRED env is allowed
    ok = validate_deepinfer_serving_config(
        {"profile": "local-mock", "kv_transfer_config": {"required": True}},
        env={"UCM_REQUIRED": "1"},
    )
    assert ok.kv_transfer_config.required is True
