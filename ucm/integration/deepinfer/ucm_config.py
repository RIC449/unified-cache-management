"""UCM DeepInfer adapter configuration schema, profile loader, and Fail-Closed gates.

Normative reference: PRD_UCM_DeepInfer_Adaptation_v1.3.md FR-01 & Appendix C.1/C.2.
Pure Python standard library runtime (uses PyYAML if available, else built-in YAML subset parser).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Optional

from ucm.integration.deepinfer.spi import (
    ERR_ALLOW_PLAINTEXT_BLOCKED,
    ERR_INVALID_CONFIG,
    ERR_LAYOUT_MISMATCH,
    ERR_SPI_VERSION_MISMATCH,
    ERR_UNKNOWN_CONFIG_KEY,
    ERR_WEIGHTS_MANIFEST_MISMATCH,
    SPI_VERSION,
    SpiError,
)
from ucm.integration.deepinfer.ucm_checksum import (
    SUPPORTED_CHECKSUM_ALGOS,
    require_checksum_algo_available,
)

VALID_PROFILES: frozenset[str] = frozenset(
    {
        "local-mock",
        "local-single-node",
        "benchmark-parity",
        "prod-normal",
        "prod-pd",
    }
)
PROD_PROFILES: frozenset[str] = frozenset({"prod-normal", "prod-pd"})
NONE_CHECKSUM_PROFILES: frozenset[str] = frozenset({"local-mock", "benchmark-parity"})
DIGEST_CACHE_ALLOWED_PROFILES: frozenset[str] = frozenset(
    {"local-mock", "local-single-node", "benchmark-parity"}
)

VALID_BACKEND_TYPES: frozenset[str] = frozenset({"posix", "tiered"})
VALID_YOCO_MODES: frozenset[str] = frozenset({"off", "mask", "compact"})
VALID_BACKPRESSURE_POLICIES: frozenset[str] = frozenset({"drop_write", "block"})
# Matches UCM PosixStore `global_config.h:40` / `posix_store.cc:288-299` ("psync" | "aio")
VALID_POSIX_IO_ENGINES: frozenset[str] = frozenset({"psync", "aio"})

# Explicitly rejected DeepInfer-owned or deprecated keys (Appendix C.1)
DEEPINFER_OWNED_KEYS: frozenset[str] = frozenset(
    {
        "required",
        "UCM_REQUIRED",
        "mode",
        "role",
        "security",
        "allow_untrusted_tenant_header",
        "allow_custom_connector",
        "limits",
        "timeouts",
        "pd",
        "kv_transfer_config",
        "capacity_gb",
    }
)

# Phase 3 keys gated in Phase 1 (Appendix C.2)
PHASE3_GATED_KEYS: frozenset[str] = frozenset(
    {
        "pin_lease_ttl_sec",
        "gc_lease_ttl_sec",
        "gc_grace_period_sec",
        "lease_coordinator_endpoint",
        "namespace_idle_ttl_hours",
        "node_id",
        "multi_node_gc",
    }
)

ENV_PREFIX = "DEEPINFER_UCM_"


def parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse YAML via PyYAML if installed, else a pure-stdlib YAML subset parser."""
    try:
        import yaml  # type: ignore[import-not-found]

        loaded = yaml.safe_load(text)
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            raise SpiError(ERR_INVALID_CONFIG, "Top-level YAML config must be a mapping", fail_closed=True)
        return loaded
    except ImportError:
        return _stdlib_parse_yaml(text)


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("null", "Null", "NULL", "~", ""):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if val == "[]":
        return []
    if val == "{}":
        return {}
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _stdlib_parse_yaml(text: str) -> dict[str, Any]:
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.strip()))

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(lines):
            return {}, idx
        if lines[idx][1].startswith("- "):
            arr: list[Any] = []
            while idx < len(lines) and lines[idx][0] >= min_indent and lines[idx][1].startswith("- "):
                item_str = lines[idx][1][2:].strip()
                if ":" in item_str and not (item_str.startswith('"') or item_str.startswith("'")):
                    k, v = item_str.split(":", 1)
                    item_dict: dict[str, Any] = {k.strip(): _parse_yaml_scalar(v)}
                    base_indent = lines[idx][0]
                    idx += 1
                    while idx < len(lines) and lines[idx][0] > base_indent:
                        sub_k, sub_v = lines[idx][1].split(":", 1)
                        item_dict[sub_k.strip()] = _parse_yaml_scalar(sub_v)
                        idx += 1
                    arr.append(item_dict)
                else:
                    arr.append(_parse_yaml_scalar(item_str))
                    idx += 1
            return arr, idx

        mapping: dict[str, Any] = {}
        while idx < len(lines):
            indent, content = lines[idx]
            if indent < min_indent:
                break
            if ":" not in content:
                raise SpiError(ERR_INVALID_CONFIG, f"Malformed YAML line: {content!r}", fail_closed=True)
            k, v = content.split(":", 1)
            key = k.strip()
            v_str = v.strip()
            idx += 1
            if v_str == "":
                if idx < len(lines) and lines[idx][0] > indent:
                    nested, idx = parse_block(idx, lines[idx][0])
                    mapping[key] = nested
                else:
                    mapping[key] = None
            else:
                mapping[key] = _parse_yaml_scalar(v_str)
        return mapping, idx

    parsed, _ = parse_block(0, 0)
    if not isinstance(parsed, dict):
        raise SpiError(ERR_INVALID_CONFIG, "Top-level YAML config must be a mapping", fail_closed=True)
    return parsed


def validate_safe_path(
    path_str: Optional[str],
    *,
    field_name: str,
    allowed_base: Optional[Path] = None,
    allow_none: bool = True,
) -> Optional[str]:
    """Reject path traversal (`..`), NUL bytes, and symlink escapes outside `allowed_base`."""
    if path_str is None:
        if allow_none:
            return None
        raise SpiError(ERR_INVALID_CONFIG, f"{field_name} must not be None", fail_closed=True)
    if not isinstance(path_str, str) or not path_str.strip():
        raise SpiError(ERR_INVALID_CONFIG, f"{field_name} must be a non-empty string", fail_closed=True)
    if "\x00" in path_str:
        raise SpiError(ERR_INVALID_CONFIG, f"{field_name} contains NUL byte", fail_closed=True)

    normalized = path_str.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    if ".." in parts:
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"{field_name}={path_str!r} contains disallowed path traversal ('..')",
            fail_closed=True,
        )

    p = Path(path_str)
    if allowed_base is not None:
        base_resolved = allowed_base.resolve()
        candidate = (base_resolved / p) if not p.is_absolute() else p
        try:
            resolved = candidate.resolve()
        except OSError as exc:
            raise SpiError(ERR_INVALID_CONFIG, f"Cannot resolve {field_name}={path_str!r}: {exc}", fail_closed=True) from exc
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise SpiError(
                ERR_INVALID_CONFIG,
                f"{field_name}={path_str!r} escapes allowed base directory {str(base_resolved)!r}",
                fail_closed=True,
            ) from exc
    return path_str


@dataclass
class UcmDeepInferConfig:
    """Validated UCM adapter configuration (Appendix C.2)."""

    profile: str = "local-mock"
    spi_version: str = SPI_VERSION
    backend_type: str = "tiered"
    root: str = ".ucm_local_mock_store"
    model_root: Optional[str] = None
    model_id: str = "test-model"
    dtype: str = "bfloat16"
    revision: str = "test"
    allow_plaintext: bool = True
    security_exception_id: Optional[str] = None
    block_checksum_algo: str = "crc32c"
    weights_manifest_path: Optional[str] = None
    weights_allow_full_recompute: bool = True
    weights_digest_cache: bool = False
    model_config_path: Optional[str] = None
    block_size: int = 128
    cp_size: int = 1
    stride: int = 128
    yoco: str = "off"
    mtp: bool = False
    mtp_varlen: bool = False
    zos: bool = False
    keep_tokens: int = 0
    keep_tokens_conservative: bool = False
    recompute_window: int = 128
    max_decode_recompute_tokens: int = 128
    snapshot_interval_tokens: int = 32768
    load_tokens_threshold: int = 0
    persist_token_threshold: int = 0
    tenant_isolation: bool = True
    async_store: bool = True
    max_pending: int = 64
    timeout_ms: int = 5000
    backpressure_policy: str = "drop_write"
    io_direct: bool = False
    posix_io_engine: str = "psync"
    posix_capacity_gb: int = 0
    cache_buffer_capacity_gb: int = 1
    orphan_tmp_ttl_s: int = 3600
    bypass_l1: bool = False
    metrics_config_path: Optional[str] = None
    enable_record_traces: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ALLOWED_UCM_KEYS: frozenset[str] = frozenset(f.name for f in fields(UcmDeepInferConfig))

_BOOL_FIELDS: frozenset[str] = frozenset(
    {
        "allow_plaintext",
        "weights_allow_full_recompute",
        "weights_digest_cache",
        "mtp",
        "mtp_varlen",
        "zos",
        "keep_tokens_conservative",
        "tenant_isolation",
        "async_store",
        "io_direct",
        "bypass_l1",
        "enable_record_traces",
    }
)
_INT_FIELDS: frozenset[str] = frozenset(
    {
        "block_size",
        "cp_size",
        "stride",
        "keep_tokens",
        "recompute_window",
        "max_decode_recompute_tokens",
        "snapshot_interval_tokens",
        "load_tokens_threshold",
        "persist_token_threshold",
        "max_pending",
        "timeout_ms",
        "posix_capacity_gb",
        "cache_buffer_capacity_gb",
        "orphan_tmp_ttl_s",
    }
)
_OPTIONAL_STR_FIELDS: frozenset[str] = frozenset(
    {
        "model_root",
        "security_exception_id",
        "weights_manifest_path",
        "model_config_path",
        "metrics_config_path",
    }
)


def _coerce_env_value(key: str, raw: str) -> Any:
    if key in _BOOL_FIELDS:
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise SpiError(ERR_INVALID_CONFIG, f"Invalid bool env value for {key}: {raw!r}", fail_closed=True)
    if key in _INT_FIELDS:
        try:
            return int(raw.strip())
        except ValueError as exc:
            raise SpiError(ERR_INVALID_CONFIG, f"Invalid int env value for {key}: {raw!r}", fail_closed=True) from exc
    if key in _OPTIONAL_STR_FIELDS and raw.strip().lower() in ("", "null", "none"):
        return None
    return raw


def _check_keys_allowed(raw: Mapping[str, Any]) -> None:
    for key in raw:
        if key in DEEPINFER_OWNED_KEYS:
            raise SpiError(
                ERR_UNKNOWN_CONFIG_KEY,
                f"Key {key!r} is owned by DeepInfer serving/kv_transfer config (or deprecated), NOT UCM profile (Appendix C.1).",
                fail_closed=True,
            )
        if key in PHASE3_GATED_KEYS or key.startswith("handoff_"):
            raise SpiError(
                ERR_INVALID_CONFIG,
                f"Key {key!r} is a Phase 3 feature and is gated off in Phase 1 (Appendix C.2).",
                fail_closed=True,
            )
        if key not in ALLOWED_UCM_KEYS:
            raise SpiError(
                ERR_UNKNOWN_CONFIG_KEY,
                f"Unknown UCM configuration key: {key!r}",
                fail_closed=True,
            )


def _check_types(data: Mapping[str, Any]) -> None:
    for key, val in data.items():
        if key in _BOOL_FIELDS:
            if not isinstance(val, bool):
                raise SpiError(ERR_INVALID_CONFIG, f"{key} must be bool, got {type(val).__name__}", fail_closed=True)
        elif key in _INT_FIELDS:
            if isinstance(val, bool) or not isinstance(val, int):
                raise SpiError(ERR_INVALID_CONFIG, f"{key} must be int, got {type(val).__name__}", fail_closed=True)
        elif key in _OPTIONAL_STR_FIELDS:
            if val is not None and not isinstance(val, str):
                raise SpiError(ERR_INVALID_CONFIG, f"{key} must be str or null, got {type(val).__name__}", fail_closed=True)
        else:
            if not isinstance(val, str):
                raise SpiError(ERR_INVALID_CONFIG, f"{key} must be str, got {type(val).__name__}", fail_closed=True)


def validate_ucm_config(
    raw: Mapping[str, Any],
    *,
    runtime_check: bool = False,
    allowed_base: Optional[Path] = None,
) -> UcmDeepInferConfig:
    """Validate raw UCM config dict against Appendix C.2 Fail-Closed rules."""
    _check_keys_allowed(raw)
    merged = UcmDeepInferConfig().to_dict()
    # Apply profile-appropriate default for weights_allow_full_recompute when not explicitly given
    if "weights_allow_full_recompute" not in raw:
        prof_hint = raw.get("profile", "local-mock")
        if prof_hint in PROD_PROFILES or prof_hint == "benchmark-parity":
            merged["weights_allow_full_recompute"] = False
    merged.update(raw)
    _check_types(merged)
    cfg = UcmDeepInferConfig(**merged)

    if cfg.profile not in VALID_PROFILES:
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"Unknown profile={cfg.profile!r}; expected one of {sorted(VALID_PROFILES)}",
            fail_closed=True,
        )
    if cfg.spi_version != SPI_VERSION:
        raise SpiError(
            ERR_SPI_VERSION_MISMATCH,
            f"SPI version mismatch: config has {cfg.spi_version!r}, expected {SPI_VERSION!r}",
            fail_closed=True,
        )

    if cfg.backend_type not in VALID_BACKEND_TYPES:
        raise SpiError(ERR_INVALID_CONFIG, f"Invalid backend_type={cfg.backend_type!r}", fail_closed=True)
    if cfg.yoco not in VALID_YOCO_MODES:
        raise SpiError(ERR_INVALID_CONFIG, f"Invalid yoco={cfg.yoco!r}; expected one of {sorted(VALID_YOCO_MODES)}", fail_closed=True)
    if cfg.backpressure_policy not in VALID_BACKPRESSURE_POLICIES:
        raise SpiError(ERR_INVALID_CONFIG, f"Invalid backpressure_policy={cfg.backpressure_policy!r}", fail_closed=True)
    if cfg.posix_io_engine not in VALID_POSIX_IO_ENGINES:
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"Invalid posix_io_engine={cfg.posix_io_engine!r}; UCM PosixStore supports {sorted(VALID_POSIX_IO_ENGINES)}",
            fail_closed=True,
        )
    if cfg.posix_io_engine == "aio" and not cfg.io_direct:
        raise SpiError(
            ERR_INVALID_CONFIG,
            "posix_io_engine='aio' requires io_direct=true (per UCM PosixStore config spec)",
            fail_closed=True,
        )

    if cfg.block_checksum_algo not in SUPPORTED_CHECKSUM_ALGOS:
        raise SpiError(ERR_INVALID_CONFIG, f"Invalid block_checksum_algo={cfg.block_checksum_algo!r}", fail_closed=True)
    if cfg.block_checksum_algo == "none" and cfg.profile not in NONE_CHECKSUM_PROFILES:
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"block_checksum_algo='none' is only permitted in {sorted(NONE_CHECKSUM_PROFILES)}, forbidden in {cfg.profile!r}",
            fail_closed=True,
        )

    # Layout guard (Phase 1/2: block_size=128, cp_size=1, stride=128)
    if cfg.block_size != 128 or cfg.cp_size != 1 or cfg.stride != 128:
        raise SpiError(
            ERR_LAYOUT_MISMATCH,
            f"Unsupported layout: block_size={cfg.block_size}, cp_size={cfg.cp_size}, stride={cfg.stride} (Phase 1 requires 128/1/128)",
            fail_closed=True,
        )

    # Numeric & alignment ranges
    if cfg.snapshot_interval_tokens < cfg.stride or cfg.snapshot_interval_tokens % cfg.stride != 0:
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"snapshot_interval_tokens={cfg.snapshot_interval_tokens} must be a positive multiple of stride={cfg.stride}",
            fail_closed=True,
        )
    if cfg.recompute_window < 0 or cfg.recompute_window % cfg.stride != 0:
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"recompute_window={cfg.recompute_window} must be >= 0 and a multiple of stride={cfg.stride} (Appendix B.7)",
            fail_closed=True,
        )
    if cfg.keep_tokens < 0:
        raise SpiError(ERR_INVALID_CONFIG, f"keep_tokens={cfg.keep_tokens} must be >= 0", fail_closed=True)
    if cfg.max_decode_recompute_tokens < 0:
        raise SpiError(ERR_INVALID_CONFIG, "max_decode_recompute_tokens must be >= 0", fail_closed=True)
    if cfg.load_tokens_threshold < 0 or cfg.persist_token_threshold < 0:
        raise SpiError(ERR_INVALID_CONFIG, "load_tokens_threshold and persist_token_threshold must be >= 0", fail_closed=True)
    if cfg.max_pending <= 0 or cfg.timeout_ms <= 0:
        raise SpiError(ERR_INVALID_CONFIG, "max_pending and timeout_ms must be > 0", fail_closed=True)
    if cfg.posix_capacity_gb < 0 or cfg.cache_buffer_capacity_gb < 0:
        raise SpiError(ERR_INVALID_CONFIG, "posix_capacity_gb and cache_buffer_capacity_gb must be >= 0", fail_closed=True)
    if cfg.orphan_tmp_ttl_s < 0:
        raise SpiError(ERR_INVALID_CONFIG, "orphan_tmp_ttl_s must be >= 0", fail_closed=True)

    if not cfg.model_id.strip() or not cfg.dtype.strip() or not cfg.revision.strip():
        raise SpiError(ERR_INVALID_CONFIG, "model_id, dtype, and revision must be non-empty", fail_closed=True)

    if not cfg.tenant_isolation and cfg.profile != "local-mock":
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"tenant_isolation=false is only allowed in 'local-mock', forbidden in {cfg.profile!r}",
            fail_closed=True,
        )

    if cfg.weights_digest_cache and cfg.profile not in DIGEST_CACHE_ALLOWED_PROFILES:
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"weights_digest_cache=true is forbidden in {cfg.profile!r}",
            fail_closed=True,
        )

    # Path traversal / symlink safety checks
    validate_safe_path(cfg.root, field_name="root", allowed_base=allowed_base, allow_none=False)
    validate_safe_path(cfg.model_root, field_name="model_root", allowed_base=allowed_base, allow_none=True)
    rel_model_base = Path(cfg.model_root) if cfg.model_root is not None else allowed_base
    manifest_base = rel_model_base if (cfg.weights_manifest_path and not Path(cfg.weights_manifest_path).is_absolute()) else allowed_base
    mcfg_base = rel_model_base if (cfg.model_config_path and not Path(cfg.model_config_path).is_absolute()) else allowed_base
    validate_safe_path(cfg.weights_manifest_path, field_name="weights_manifest_path", allowed_base=manifest_base, allow_none=True)
    validate_safe_path(cfg.model_config_path, field_name="model_config_path", allowed_base=mcfg_base, allow_none=True)
    validate_safe_path(cfg.metrics_config_path, field_name="metrics_config_path", allowed_base=allowed_base, allow_none=True)

    is_prod = cfg.profile in PROD_PROFILES
    if is_prod:
        # Prod profiles must explicitly specify model identity (never silently use local-mock defaults)
        for req_id_field in ("model_id", "dtype", "revision"):
            if req_id_field not in raw or not str(raw.get(req_id_field, "")).strip():
                raise SpiError(
                    ERR_INVALID_CONFIG,
                    f"Profile {cfg.profile!r} requires explicit non-empty {req_id_field!r} (Appendix C.2).",
                    fail_closed=True,
                )
        if cfg.allow_plaintext:
            if not cfg.security_exception_id or not cfg.security_exception_id.strip():
                raise SpiError(
                    ERR_ALLOW_PLAINTEXT_BLOCKED,
                    f"Profile {cfg.profile!r} with allow_plaintext=true requires non-empty security_exception_id (Q14/Q20).",
                    fail_closed=True,
                )
        if cfg.weights_manifest_path is None and not cfg.weights_allow_full_recompute:
            raise SpiError(
                ERR_WEIGHTS_MANIFEST_MISMATCH,
                f"Profile {cfg.profile!r} requires weights_manifest_path unless weights_allow_full_recompute=true.",
                fail_closed=True,
            )
        # Prevent implicit CWD scanning when model_root is null and manifest/model_config is a bare filename
        if cfg.model_root is None:
            for path_field, path_val in (
                ("weights_manifest_path", cfg.weights_manifest_path),
                ("model_config_path", cfg.model_config_path),
            ):
                if path_val is not None:
                    parent_dir = str(Path(path_val).parent)
                    if parent_dir in ("", "."):
                        raise SpiError(
                            ERR_INVALID_CONFIG,
                            f"Profile {cfg.profile!r} forbids bare filename {path_field}={path_val!r} when model_root is null (prevents implicit CWD scan).",
                            fail_closed=True,
                        )

    if runtime_check:
        validate_runtime_gates(cfg)

    return cfg


def load_model_config_window_size(model_config_path: Optional[Path]) -> Optional[int]:
    """Read and validate optional `model_config_path` JSON; return `window_size` if defined."""
    if model_config_path is None:
        return None
    if not model_config_path.is_file():
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"model_config_path does not exist: {model_config_path}",
            fail_closed=True,
        )
    import json

    try:
        data = json.loads(model_config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"model_config_path is not valid JSON ({model_config_path}): {exc}",
            fail_closed=True,
        ) from exc
    if not isinstance(data, dict):
        raise SpiError(ERR_INVALID_CONFIG, f"model_config_path must be a JSON object: {model_config_path}", fail_closed=True)
    ws = data.get("window_size")
    if isinstance(ws, int) and ws > 0:
        return ws
    if isinstance(ws, list) and ws and isinstance(ws[0], int) and ws[0] > 0:
        return ws[0]
    return None


def validate_runtime_gates(cfg: UcmDeepInferConfig) -> None:
    """Enforce runtime Fail-Closed gates during connector initialization."""
    if not cfg.allow_plaintext:
        raise SpiError(
            ERR_ALLOW_PLAINTEXT_BLOCKED,
            "allow_plaintext=false is Fail-Closed in Phase 1-3 because at-rest encryption is not yet implemented (Q14).",
            fail_closed=True,
        )
    require_checksum_algo_available(cfg.block_checksum_algo)

    _, _, mcfg_path = resolve_model_paths(cfg)
    ws_from_cfg = load_model_config_window_size(mcfg_path)
    if cfg.yoco != "off" and cfg.keep_tokens > 0:
        env_bt_raw = os.environ.get("DEEPINFER_MAX_BACKTRACKING_TOKENS", "0")
        try:
            env_bt = max(0, int(env_bt_raw))
        except ValueError:
            env_bt = 0
        ws = ws_from_cfg if ws_from_cfg is not None else 128
        min_keep = ws + env_bt
        if cfg.keep_tokens < min_keep:
            raise SpiError(
                ERR_INVALID_CONFIG,
                f"YoCo mode={cfg.yoco!r} requires keep_tokens >= window_size({ws}) + max_backtracking({env_bt}) = {min_keep}, got {cfg.keep_tokens}",
                fail_closed=True,
            )


def resolve_model_paths(cfg: UcmDeepInferConfig) -> tuple[Optional[Path], Optional[Path], Optional[Path]]:
    """Resolve `(model_root, manifest_path, model_config_path)` cleanly without double-joining (C.2)."""
    mroot: Optional[Path] = Path(cfg.model_root) if cfg.model_root is not None else None

    manifest_path: Optional[Path] = None
    if cfg.weights_manifest_path is not None:
        mp = Path(cfg.weights_manifest_path)
        if mroot is not None:
            manifest_path = mp if mp.is_absolute() else (mroot / mp)
        else:
            manifest_path = mp
            parent_str = str(mp.parent)
            if parent_str not in ("", ".") or cfg.profile not in PROD_PROFILES:
                mroot = mp.parent

    model_config_path: Optional[Path] = None
    if cfg.model_config_path is not None:
        mcp = Path(cfg.model_config_path)
        if cfg.model_root is not None:
            model_config_path = mcp if mcp.is_absolute() else (Path(cfg.model_root) / mcp)
        else:
            model_config_path = mcp
            if mroot is None:
                parent_str = str(mcp.parent)
                if parent_str not in ("", ".") or cfg.profile not in PROD_PROFILES:
                    mroot = mcp.parent

    return mroot, manifest_path, model_config_path


def resolve_model_root(cfg: UcmDeepInferConfig) -> Optional[Path]:
    """Resolve model root per Appendix C.2: model_root -> dirname(manifest) -> dirname(model_config)."""
    mroot, _, _ = resolve_model_paths(cfg)
    return mroot


def resolve_ucm_profile_path(profile_or_path: str, ucm_repo_root: Optional[str | Path] = None) -> Path:
    validate_safe_path(profile_or_path, field_name="ucm_profile", allow_none=False)
    p = Path(profile_or_path)
    if p.suffix.lower() in (".yaml", ".yml") and p.is_file():
        return p.resolve()
    repo_root = Path(ucm_repo_root) if ucm_repo_root is not None else Path(__file__).resolve().parents[3]
    candidate = repo_root / "configs" / "profiles" / f"{profile_or_path}.yaml"
    if not candidate.is_file():
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"UCM profile not found: {profile_or_path!r} (looked at {candidate})",
            fail_closed=True,
        )
    return candidate.resolve()


def load_ucm_config(
    *,
    profile: Optional[str] = None,
    config_path: Optional[str | Path] = None,
    env: Optional[Mapping[str, str]] = None,
    cli_overrides: Optional[Mapping[str, Any]] = None,
    ucm_repo_root: Optional[str | Path] = None,
    allowed_base: Optional[Path] = None,
    runtime_check: bool = False,
) -> UcmDeepInferConfig:
    """Load UCM config with strict precedence: CLI > DEEPINFER_UCM_* env > YAML > defaults."""
    env_map = os.environ if env is None else env
    repo_root_path = Path(ucm_repo_root) if ucm_repo_root is not None else None

    yaml_data: dict[str, Any] = {}
    chosen_config_path = config_path
    # Precedence for choosing which profile YAML to load: CLI > DEEPINFER_UCM_PROFILE > explicit arg
    chosen_profile = profile
    env_prof = env_map.get(f"{ENV_PREFIX}PROFILE")
    if env_prof:
        chosen_profile = env_prof
    if cli_overrides and cli_overrides.get("profile") is not None:
        chosen_profile = str(cli_overrides["profile"])
    if chosen_config_path is None:
        env_cfg = env_map.get(f"{ENV_PREFIX}CONFIG")
        if env_cfg:
            chosen_config_path = env_cfg

    if chosen_config_path is not None:
        validate_safe_path(str(chosen_config_path), field_name="config_path", allowed_base=allowed_base, allow_none=False)
        path_obj = Path(chosen_config_path)
        if not path_obj.is_file() and not path_obj.is_absolute() and repo_root_path is not None:
            for cand in (repo_root_path / path_obj, repo_root_path / "configs" / "profiles" / path_obj):
                if cand.is_file():
                    path_obj = cand
                    break
        if not path_obj.is_file():
            raise SpiError(ERR_INVALID_CONFIG, f"Config file does not exist: {path_obj}", fail_closed=True)
        yaml_data = parse_simple_yaml(path_obj.read_text(encoding="utf-8"))
    elif chosen_profile is not None:
        path_obj = resolve_ucm_profile_path(chosen_profile, ucm_repo_root=repo_root_path)
        yaml_data = parse_simple_yaml(path_obj.read_text(encoding="utf-8"))
        if yaml_data.get("profile") is not None and yaml_data.get("profile") != chosen_profile:
            raise SpiError(
                ERR_INVALID_CONFIG,
                f"Profile YAML {path_obj} declares profile={yaml_data.get('profile')!r}, expected {chosen_profile!r}",
                fail_closed=True,
            )

    _check_keys_allowed(yaml_data)

    meta_env_keys = {"REPO_ROOT", "CONFIG"}
    env_overrides: dict[str, Any] = {}
    for k, v in env_map.items():
        if not k.startswith(ENV_PREFIX):
            continue
        suffix = k[len(ENV_PREFIX) :]
        if suffix in meta_env_keys:
            continue
        field_key = suffix.lower()
        if field_key in DEEPINFER_OWNED_KEYS:
            raise SpiError(
                ERR_UNKNOWN_CONFIG_KEY,
                f"Environment variable {k!r} targets DeepInfer-owned key {field_key!r}, not UCM config.",
                fail_closed=True,
            )
        if field_key not in ALLOWED_UCM_KEYS:
            raise SpiError(ERR_UNKNOWN_CONFIG_KEY, f"Unknown env config key: {k!r}", fail_closed=True)
        env_overrides[field_key] = _coerce_env_value(field_key, v)

    merged: dict[str, Any] = {}
    merged.update(yaml_data)
    merged.update(env_overrides)
    if cli_overrides:
        _check_keys_allowed(cli_overrides)
        merged.update(cli_overrides)

    return validate_ucm_config(merged, runtime_check=runtime_check, allowed_base=allowed_base)
