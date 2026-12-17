"""Weights digest, namespace, prefix hash chain, snapshot planning, and YoCo keep_tokens.

Normative reference: PRD_UCM_DeepInfer_Adaptation_v1.3.md FR-02 & Appendix B.4/B.7.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from ucm.integration.deepinfer.spi import (
    DEFAULT_ENGINE_VERSION,
    ERR_INVALID_CONFIG,
    ERR_LAYOUT_MISMATCH,
    ERR_TENANT_REQUIRED,
    ERR_WEIGHTS_MANIFEST_MISMATCH,
    KV_FORMAT_VERSION,
    SPI_VERSION,
    SpiError,
)

WEIGHT_EXTENSIONS: frozenset[str] = frozenset({".safetensors", ".bin", ".pt", ".pth"})
REQUIRED_CONFIG_FILES: frozenset[str] = frozenset({"config.json", "tokenizer_config.json"})
TOKENIZER_ANY_OF: frozenset[str] = frozenset({"tokenizer.json", "tokenizer.model"})
OPTIONAL_INCLUDE_FILES: frozenset[str] = frozenset(
    {
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "chat_template.json",
        "chat_template.jinja",
        "generation_config.json",
        "added_tokens.json",
    }
)
IGNORED_DIR_NAMES: frozenset[str] = frozenset({".git", "__pycache__"})
IGNORED_SUFFIXES: frozenset[str] = frozenset({".tmp", ".lock"})
MANIFEST_FILENAME = "WEIGHTS_MANIFEST.sha256"

# Built-in deterministic mock fixture digest (Appendix B.4 known answer for local-mock when model_root is null)
MOCK_FIXTURE_WEIGHTS_DIGEST = "375de155436271d3f9764154664297643b34c88d25aa79c54b49ad0df06af82a"


def canonical_json(obj: Any) -> bytes:
    """Appendix B.1/B.4 canonical JSON UTF-8 bytes (sorted keys, compact, no NaN/Inf)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _normalize_relpath(model_root: Path, file_path: Path) -> str:
    root_resolved = model_root.resolve()
    file_resolved = file_path.resolve()
    try:
        rel = file_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise SpiError(
            ERR_WEIGHTS_MANIFEST_MISMATCH,
            f"File {file_path} escapes model root {model_root} (symlink escape rejected).",
            fail_closed=True,
        ) from exc
    rel_posix = rel.as_posix()
    if ".." in rel_posix.split("/"):
        raise SpiError(ERR_WEIGHTS_MANIFEST_MISMATCH, f"Invalid relative path: {rel_posix}", fail_closed=True)
    return rel_posix


def scan_model_files(
    model_root: Path,
    *,
    manifest_listed: Optional[Iterable[str]] = None,
    require_core: bool = True,
) -> tuple[list[str], list[str]]:
    """Scan model root per FR-02.1. Returns (included_relpaths_sorted, ignored_extra_relpaths_sorted)."""
    root_resolved = model_root.resolve()
    if not root_resolved.is_dir():
        raise SpiError(ERR_WEIGHTS_MANIFEST_MISMATCH, f"Model root does not exist: {model_root}", fail_closed=True)

    manifest_set = set(manifest_listed or ())
    included: set[str] = set()
    ignored_extra: set[str] = set()

    has_weight = False
    has_config = False
    has_tok_cfg = False
    has_tok_any = False

    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIR_NAMES]
        for fname in filenames:
            if fname == MANIFEST_FILENAME:
                continue
            p = Path(dirpath) / fname
            if p.suffix.lower() in IGNORED_SUFFIXES:
                continue
            if p.is_symlink():
                _normalize_relpath(root_resolved, p)
            if not p.is_file():
                continue

            rel = _normalize_relpath(root_resolved, p)
            is_weight = p.suffix.lower() in WEIGHT_EXTENSIONS
            is_core_cfg = rel in REQUIRED_CONFIG_FILES
            is_core_tok = rel in TOKENIZER_ANY_OF
            is_opt = rel in OPTIONAL_INCLUDE_FILES
            is_listed = rel in manifest_set

            if is_weight:
                has_weight = True
            if rel == "config.json":
                has_config = True
            if rel == "tokenizer_config.json":
                has_tok_cfg = True
            if is_core_tok:
                has_tok_any = True

            if is_weight or is_core_cfg or is_core_tok or is_opt or is_listed:
                included.add(rel)
            else:
                ignored_extra.add(rel)

    if require_core:
        missing: list[str] = []
        if not has_weight:
            missing.append("weight shards (*.safetensors/*.bin/*.pt/*.pth)")
        if not has_config:
            missing.append("config.json")
        if not has_tok_cfg:
            missing.append("tokenizer_config.json")
        if not has_tok_any:
            missing.append("tokenizer.json or tokenizer.model")
        if missing:
            raise SpiError(
                ERR_WEIGHTS_MANIFEST_MISMATCH,
                f"Core required model files missing in {model_root}: {', '.join(missing)}",
                fail_closed=True,
            )

    return sorted(included), sorted(ignored_extra)


def compute_weights_digest_from_hashes(file_hashes: Mapping[str, str]) -> str:
    """Aggregate relpath -> sha256_hex per FR-02.1 / Appendix B.4."""
    h = hashlib.sha256()
    for relpath in sorted(file_hashes.keys()):
        hex_digest = file_hashes[relpath].lower()
        h.update(relpath.encode("utf-8"))
        h.update(b"\x00")
        h.update(hex_digest.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def compute_weights_digest_for_files(model_root: Path, relpaths: Sequence[str]) -> tuple[str, dict[str, str], int]:
    file_hashes: dict[str, str] = {}
    total_bytes = 0
    root_resolved = model_root.resolve()
    for rel in sorted(relpaths):
        if ".." in rel.replace("\\", "/").split("/"):
            raise SpiError(ERR_WEIGHTS_MANIFEST_MISMATCH, f"Unsafe relpath: {rel!r}", fail_closed=True)
        fpath = root_resolved / rel
        if not fpath.is_file():
            raise SpiError(ERR_WEIGHTS_MANIFEST_MISMATCH, f"Missing file in model root: {rel!r}", fail_closed=True)
        norm_rel = _normalize_relpath(root_resolved, fpath)
        file_hashes[norm_rel] = _file_sha256(fpath)
        total_bytes += fpath.stat().st_size
    return compute_weights_digest_from_hashes(file_hashes), file_hashes, total_bytes


def parse_weights_manifest(manifest_path: Path) -> tuple[dict[str, str], Optional[str], dict[str, int]]:
    if not manifest_path.is_file():
        raise SpiError(
            ERR_WEIGHTS_MANIFEST_MISMATCH,
            f"Weights manifest not found: {manifest_path}",
            fail_closed=True,
        )
    expected_hashes: dict[str, str] = {}
    expected_sizes: dict[str, int] = {}
    declared_digest: Optional[str] = None
    for lineno, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if body.startswith("weights_digest:"):
                declared_digest = body.split(":", 1)[1].strip().lower()
            elif body.startswith("size "):
                parts = body.split(" ", 2)
                if len(parts) == 3:
                    try:
                        expected_sizes[parts[2].strip().replace("\\", "/")] = int(parts[1])
                    except ValueError:
                        pass
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise SpiError(
                ERR_WEIGHTS_MANIFEST_MISMATCH,
                f"Malformed manifest line {lineno}: {line!r}",
                fail_closed=True,
            )
        digest_hex, rel = parts[0].lower(), parts[1].strip()
        if rel.startswith("*"):
            rel = rel[1:]
        rel = rel.replace("\\", "/")
        if len(digest_hex) != 64 or any(c not in "0123456789abcdef" for c in digest_hex):
            raise SpiError(
                ERR_WEIGHTS_MANIFEST_MISMATCH,
                f"Invalid SHA-256 hex at manifest line {lineno}: {digest_hex!r}",
                fail_closed=True,
            )
        if ".." in rel.split("/") or rel.startswith("/"):
            raise SpiError(
                ERR_WEIGHTS_MANIFEST_MISMATCH,
                f"Unsafe path at manifest line {lineno}: {rel!r}",
                fail_closed=True,
            )
        if rel in expected_hashes:
            raise SpiError(
                ERR_WEIGHTS_MANIFEST_MISMATCH,
                f"Duplicate entry in manifest: {rel!r}",
                fail_closed=True,
            )
        expected_hashes[rel] = digest_hex
    return expected_hashes, declared_digest, expected_sizes


def generate_weights_manifest(model_root: Path, output_path: Optional[Path] = None, *, require_core: bool = True) -> dict[str, Any]:
    included, ignored = scan_model_files(model_root, require_core=require_core)
    digest, file_hashes, total_bytes = compute_weights_digest_for_files(model_root, included)
    lines = [
        "# UCM DeepInfer Weights Manifest (FR-02.1)",
        f"# weights_digest: {digest}",
        f"# total_bytes: {total_bytes}",
        f"# file_count: {len(included)}",
    ]
    for rel in sorted(file_hashes):
        size = (model_root / rel).stat().st_size
        lines.append(f"# size {size} {rel}")
    for rel in sorted(file_hashes):
        lines.append(f"{file_hashes[rel]}  {rel}")
    content = "\n".join(lines) + "\n"
    out = output_path or (model_root / MANIFEST_FILENAME)
    out.write_text(content, encoding="utf-8")
    return {
        "manifest_path": str(out),
        "weights_digest": digest,
        "total_bytes": total_bytes,
        "file_count": len(included),
        "files": sorted(file_hashes),
        "ignored_extra": ignored,
    }


def verify_and_compute_weights_digest(
    model_root: Path,
    *,
    manifest_path: Optional[Path] = None,
    weights_digest_cache: bool = False,
    cache_file: Optional[Path] = None,
    require_core: bool = True,
) -> tuple[str, list[str]]:
    expected_hashes: Optional[dict[str, str]] = None
    declared_digest: Optional[str] = None
    expected_sizes: dict[str, int] = {}

    if manifest_path is not None:
        expected_hashes, declared_digest, expected_sizes = parse_weights_manifest(manifest_path)

    included, ignored_extra = scan_model_files(
        model_root,
        manifest_listed=expected_hashes.keys() if expected_hashes is not None else None,
        require_core=require_core,
    )

    if expected_hashes is not None:
        included_set = set(included)
        manifest_set = set(expected_hashes.keys())
        uncovered = sorted(included_set - manifest_set)
        if uncovered:
            raise SpiError(
                ERR_WEIGHTS_MANIFEST_MISMATCH,
                f"Manifest does not cover scanned model files: {uncovered}",
                fail_closed=True,
            )
        extra_in_manifest = sorted(manifest_set - included_set)
        if extra_in_manifest:
            raise SpiError(
                ERR_WEIGHTS_MANIFEST_MISMATCH,
                f"Manifest contains extra/missing entries outside scanned set: {extra_in_manifest}",
                fail_closed=True,
            )

    if weights_digest_cache and manifest_path is None and cache_file is not None and cache_file.is_file():
        sig = _build_cache_signature(model_root, included)
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("signature") == sig and isinstance(cached.get("weights_digest"), str):
                return cached["weights_digest"], ignored_extra
        except Exception:
            pass

    digest, actual_hashes, _ = compute_weights_digest_for_files(model_root, included)

    if expected_hashes is not None:
        for rel, exp_sha in expected_hashes.items():
            if rel in expected_sizes:
                actual_sz = (model_root / rel).stat().st_size
                if actual_sz != expected_sizes[rel]:
                    raise SpiError(
                        ERR_WEIGHTS_MANIFEST_MISMATCH,
                        f"File size mismatch for {rel}: expected {expected_sizes[rel]}, got {actual_sz}",
                        fail_closed=True,
                    )
            act_sha = actual_hashes.get(rel)
            if act_sha != exp_sha:
                raise SpiError(
                    ERR_WEIGHTS_MANIFEST_MISMATCH,
                    f"SHA-256 mismatch for {rel}: expected {exp_sha}, got {act_sha}",
                    fail_closed=True,
                )
        if declared_digest is not None and declared_digest != digest:
            raise SpiError(
                ERR_WEIGHTS_MANIFEST_MISMATCH,
                f"Manifest weights_digest mismatch: declared {declared_digest}, computed {digest}",
                fail_closed=True,
            )

    if weights_digest_cache and manifest_path is None and cache_file is not None:
        try:
            sig = _build_cache_signature(model_root, included)
            cache_file.write_text(
                json.dumps({"signature": sig, "weights_digest": digest}, sort_keys=True),
                encoding="utf-8",
            )
        except OSError:
            pass

    return digest, ignored_extra


def _build_cache_signature(model_root: Path, relpaths: Sequence[str]) -> dict[str, Any]:
    total_bytes = 0
    mtimes: list[list[Any]] = []
    for rel in sorted(relpaths):
        st = (model_root / rel).stat()
        total_bytes += st.st_size
        mtimes.append([rel, st.st_size, st.st_mtime_ns])
    return {
        "model_root": str(model_root.resolve()),
        "count": len(relpaths),
        "total_bytes": total_bytes,
        "entries": mtimes,
    }


def get_runtime_backtracking_tokens(
    *,
    max_backtracking_tokens: int = 0,
    use_nextn_decode: int = 5,
    max_nextn: int = 5,
) -> int:
    return max(max_backtracking_tokens, (3 * max_nextn + 1) if use_nextn_decode > 0 else 1)


def derive_keep_tokens(
    yoco_mode: str,
    *,
    explicit_keep_tokens: Optional[int] = None,
    window_size: int = 128,
    max_backtracking_tokens: int = 0,
    use_nextn_decode: int = 5,
    max_nextn: int = 5,
    keep_tokens_conservative: bool = False,
) -> int:
    """Derive YoCo `keep_tokens` per FR-02.6 and Q11 (4 states)."""
    if yoco_mode not in ("off", "mask", "compact"):
        raise SpiError(ERR_INVALID_CONFIG, f"Invalid yoco_mode={yoco_mode!r}", fail_closed=True)
    if yoco_mode == "off":
        val = 0 if explicit_keep_tokens is None else explicit_keep_tokens
        if val < 0:
            raise SpiError(ERR_INVALID_CONFIG, f"keep_tokens={val} must be >= 0", fail_closed=True)
        return val

    if window_size <= 0:
        raise SpiError(ERR_INVALID_CONFIG, f"YoCo mode={yoco_mode!r} requires positive window_size, got {window_size}", fail_closed=True)
    if max_backtracking_tokens < 0:
        raise SpiError(ERR_INVALID_CONFIG, f"max_backtracking_tokens={max_backtracking_tokens} must be >= 0", fail_closed=True)

    base = window_size + max_backtracking_tokens
    runtime_bt = get_runtime_backtracking_tokens(
        max_backtracking_tokens=max_backtracking_tokens,
        use_nextn_decode=use_nextn_decode,
        max_nextn=max_nextn,
    )
    conservative_val = max(base, window_size + runtime_bt)

    if explicit_keep_tokens is not None:
        if explicit_keep_tokens <= 0 or explicit_keep_tokens < base:
            raise SpiError(
                ERR_INVALID_CONFIG,
                f"YoCo mode={yoco_mode!r} requires keep_tokens >= window_size + max_backtracking_tokens ({base}), got {explicit_keep_tokens}",
                fail_closed=True,
            )
        return max(explicit_keep_tokens, conservative_val) if keep_tokens_conservative else explicit_keep_tokens

    return conservative_val if keep_tokens_conservative else base


def compute_namespace(
    *,
    tenant_id: str,
    weights_digest: str,
    model_id: str,
    revision: str,
    dtype: str,
    block_size: int = 128,
    stride: int = 128,
    cp_size: int = 1,
    mtp: bool = False,
    mtp_varlen: bool = False,
    zos: bool = False,
    yoco: str = "off",
    keep_tokens: int = 0,
    protocol_version: str = SPI_VERSION,
    kv_format_version: str = KV_FORMAT_VERSION,
    engine_version: str = DEFAULT_ENGINE_VERSION,
    tenant_isolation: bool = True,
) -> str:
    """Compute namespace `ns-<32hex>` per Appendix B.4 exact byte specification."""
    if block_size != 128 or cp_size != 1 or stride != 128:
        raise SpiError(
            ERR_LAYOUT_MISMATCH,
            f"Unsupported layout ({block_size}, {stride}, {cp_size}); Phase 1 requires (128, 128, 1).",
            fail_closed=True,
        )
    if tenant_isolation and (not isinstance(tenant_id, str) or not tenant_id.strip()):
        raise SpiError(ERR_TENANT_REQUIRED, "tenant_id must be non-empty when tenant_isolation=true", fail_closed=True)
    layout_json = canonical_json(
        [block_size, stride, cp_size, dtype, bool(mtp), bool(mtp_varlen), bool(zos), yoco, int(keep_tokens)]
    ).decode("utf-8")
    fields = [
        protocol_version,
        kv_format_version,
        engine_version,
        tenant_id,
        weights_digest,
        model_id,
        revision,
        dtype,
        layout_json,
    ]
    payload = b"UCM-DI-NS-v1\x00" + b"\x00".join(f.encode("utf-8") for f in fields)
    return "ns-" + hashlib.sha256(payload).hexdigest()[:32]


def encode_tokens(tokens: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(tokens)}I", *tokens)


def compute_prefix_root(namespace: str, tenant_id: str, media_digest: str = "") -> bytes:
    payload = (
        b"UCM-DI-PREFIX-v1\x00"
        + namespace.encode("utf-8")
        + b"\x00"
        + tenant_id.encode("utf-8")
        + b"\x00"
        + media_digest.encode("utf-8")
    )
    return hashlib.blake2b(payload, digest_size=32).digest()


def compute_prefix_chain(
    token_ids: Sequence[int],
    *,
    namespace: str,
    tenant_id: str,
    keep_tokens: int = 0,
    stride: int = 128,
    media_digest: str = "",
) -> list[tuple[str, str]]:
    usable = max(0, len(token_ids) - keep_tokens)
    num_blocks = usable // stride
    if num_blocks <= 0:
        return []

    h = compute_prefix_root(namespace, tenant_id, media_digest=media_digest)
    out: list[tuple[str, str]] = []
    for i in range(num_blocks):
        chunk = token_ids[i * stride : (i + 1) * stride]
        h = hashlib.blake2b(b"block\x00" + h + b"\x00" + encode_tokens(chunk), digest_size=32).digest()
        h_hex = h.hex()
        out.append((f"k-{h_hex[:32]}", h_hex))
    return out


def compute_block_keys(
    token_ids: Sequence[int],
    *,
    namespace: str,
    tenant_id: str,
    keep_tokens: int = 0,
    stride: int = 128,
    media_digest: str = "",
) -> list[str]:
    return [
        key
        for key, _ in compute_prefix_chain(
            token_ids,
            namespace=namespace,
            tenant_id=tenant_id,
            keep_tokens=keep_tokens,
            stride=stride,
            media_digest=media_digest,
        )
    ]


def plan_snapshots(
    prompt_len: int,
    *,
    keep_tokens: int = 0,
    stride: int = 128,
    snapshot_interval_tokens: int = 32768,
    kv_matched_tokens: int = 0,
    chunk_checkpoints: Sequence[int] = (),
) -> list[int]:
    if snapshot_interval_tokens < stride or snapshot_interval_tokens % stride != 0:
        raise SpiError(
            ERR_INVALID_CONFIG,
            f"snapshot_interval_tokens={snapshot_interval_tokens} must be a positive multiple of stride={stride}",
            fail_closed=True,
        )
    usable = max(0, prompt_len - keep_tokens)
    kv_cap = (usable // stride) * stride
    if kv_cap <= 0:
        return []

    pts: set[int] = {kv_cap}
    if 0 < kv_matched_tokens <= kv_cap and kv_matched_tokens % stride == 0:
        pts.add(kv_matched_tokens)
    k = 1
    while k * snapshot_interval_tokens <= kv_cap:
        pts.add(k * snapshot_interval_tokens)
        k += 1
    for cp in chunk_checkpoints:
        if 0 < cp <= kv_cap and cp % stride == 0:
            pts.add(cp)
    return sorted(pts)


def compute_decode_persist_boundary(end: int, *, keep_tokens: int = 0, stride: int = 128) -> int:
    usable = max(0, end - keep_tokens)
    return (usable // stride) * stride
