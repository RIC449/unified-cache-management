"""Adapter-owned pure-Python PrefixBackend: PosixBlockStore, DramBackend, TieredBackend.

Normative reference: PRD_UCM_DeepInfer_Adaptation_v1.3.md FR-03 & Appendix B.1-B.5.
Implements decoupled immutable KV block indexes (`index/<key>`, schema `ucm-di-index-v1`)
and independent snapshot State indexes (`snapshots/<key>`, schema `ucm-di-snapshot-v1`),
with split-slot L1 DRAM cache (`(ns, key, "kv")` / `(ns, key, "state")`).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from ucm.integration.deepinfer.spi import (
    ERR_ALLOW_PLAINTEXT_BLOCKED,
    ERR_INDEX_CONFLICT,
    ERR_STORAGE_UNAVAILABLE,
    INDEX_SCHEMA_VERSION,
    KV_FORMAT_VERSION,
    SNAPSHOT_SCHEMA_VERSION,
    PublishResult,
    SpiError,
)
from ucm.integration.deepinfer.ucm_block_hasher import canonical_json
from ucm.integration.deepinfer.ucm_checksum import (
    compute_checksum,
    require_checksum_algo_available,
    verify_checksum,
)

IS_WINDOWS = os.name == "nt"

DIR_FSYNC_CRASH_POINTS: frozenset[str] = frozenset(
    {
        "before_data_dir_fsync",
        "after_data_dir_fsync",
        "before_index_dir_fsync",
        "after_index_dir_fsync",
        "before_state_dir_fsync",
        "after_state_dir_fsync",
        "before_snapshot_dir_fsync",
        "after_snapshot_dir_fsync",
    }
)

CRASH_POINTS: frozenset[str] = frozenset(
    {
        "before_data_fsync",
        "after_data_fsync",
        "before_data_rename",
        "after_data_rename",
        "before_index_fsync",
        "before_index_link",
        "after_index_link",
        "before_state_fsync",
        "after_state_fsync",
        "before_state_rename",
        "after_state_rename",
        "before_snapshot_fsync",
        "before_snapshot_link",
        "after_snapshot_link",
    }
    | DIR_FSYNC_CRASH_POINTS
)


@dataclass
class BlockReadResult:
    """Result of reading one KV block (index + KV bytes) from a PrefixBackend."""

    found: bool
    key: str
    tier: str = "miss"  # "l1" | "l2" | "miss"
    index: Optional[dict[str, Any]] = None
    kv_bytes: Optional[bytes] = None
    kv_corrupt: bool = False
    index_corrupt: bool = False
    l2_kv_read_bytes: int = 0
    detail: str = ""


@dataclass
class SnapshotReadResult:
    """Result of reading one Snapshot State (`snapshots/<key>` + State bytes)."""

    found: bool
    key: str
    tier: str = "miss"  # "l1" | "l2" | "miss"
    snapshot_index: Optional[dict[str, Any]] = None
    state_bytes: Optional[bytes] = None
    state_corrupt: bool = False
    index_corrupt: bool = False
    l2_state_read_bytes: int = 0
    detail: str = ""


def _chmod_safe(path: Path, mode: int) -> bool:
    if IS_WINDOWS:
        return False
    try:
        os.chmod(path, mode)
        return True
    except OSError:
        return False


def _fsync_dir(dir_path: Path) -> bool:
    if IS_WINDOWS:
        return False
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    fd = os.open(str(dir_path), flags)
    try:
        os.fsync(fd)
        return True
    finally:
        os.close(fd)


def root_parent_chain_hash(namespace: str) -> str:
    """Appendix B.1 block-0 parent_chain_hash = sha256(namespace_utf8)."""
    return hashlib.sha256(namespace.encode("utf-8")).hexdigest()


def compute_index_hashes(entry: dict[str, Any]) -> tuple[str, str]:
    """Compute (self_sha256, chain_hash) for KV block index per Appendix B.1."""
    clean = {k: v for k, v in entry.items() if k not in ("self_sha256", "chain_hash")}
    self_sha = hashlib.sha256(canonical_json(clean)).hexdigest()
    parent_chain_hex = str(clean["parent_chain_hash"])
    chain_sha = hashlib.sha256(bytes.fromhex(parent_chain_hex) + bytes.fromhex(self_sha)).hexdigest()
    return self_sha, chain_sha


def compute_snapshot_self_hash(snap: dict[str, Any]) -> str:
    """Compute self_sha256 for snapshot index (`ucm-di-snapshot-v1`) per Appendix B.1."""
    clean = {k: v for k, v in snap.items() if k != "self_sha256"}
    return hashlib.sha256(canonical_json(clean)).hexdigest()


def is_safe_blob_relpath(rel_file: Any, expected_subdir: str) -> bool:
    """Lexical check that a metadata blob path stays strictly under `<expected_subdir>/...`."""
    if not isinstance(rel_file, str) or not rel_file or "\x00" in rel_file or "\\" in rel_file:
        return False
    if rel_file.startswith("/") or Path(rel_file).is_absolute():
        return False
    parts = rel_file.split("/")
    if len(parts) < 2 or parts[0] != expected_subdir:
        return False
    if any(p in ("", ".", "..") for p in parts):
        return False
    return True


def resolve_contained_blob_path(ns_dir: Path, rel_file: Any, expected_subdir: str) -> Optional[Path]:
    """Resolve `<ns_dir>/<rel_file>` and enforce strict containment inside `<ns_dir>/<expected_subdir>`."""
    if not is_safe_blob_relpath(rel_file, expected_subdir):
        return None
    sub_root = (ns_dir / expected_subdir).resolve()
    candidate = ns_dir / rel_file
    try:
        resolved = candidate.resolve()
        resolved.relative_to(sub_root)
    except (OSError, ValueError):
        return None
    return resolved


def verify_index_entry_integrity(
    entry: Any,
    *,
    expected_namespace: Optional[str] = None,
    expected_key: Optional[str] = None,
) -> tuple[bool, str]:
    """Validate immutable KV block index (`ucm-di-index-v1`)."""
    if not isinstance(entry, dict):
        return False, "index is not a JSON object"
    if entry.get("schema") != INDEX_SCHEMA_VERSION:
        return False, f"unexpected schema {entry.get('schema')!r}"
    required = (
        "key",
        "namespace",
        "tenant",
        "block_index",
        "prefix_hash",
        "kv",
        "parent_key",
        "parent_chain_hash",
        "self_sha256",
        "chain_hash",
        "kv_format_version",
        "created_at",
    )
    for field_name in required:
        if field_name not in entry:
            return False, f"missing field {field_name!r}"
    if expected_namespace is not None and entry["namespace"] != expected_namespace:
        return False, "namespace mismatch"
    if expected_key is not None and entry["key"] != expected_key:
        return False, "key mismatch"
    kv_meta = entry["kv"]
    if not isinstance(kv_meta, dict) or not all(k in kv_meta for k in ("file", "size", "algo", "tag")):
        return False, "malformed kv metadata"
    if not is_safe_blob_relpath(kv_meta.get("file"), "kv"):
        return False, f"unsafe kv blob path: {kv_meta.get('file')!r}"
    try:
        expected_self, expected_chain = compute_index_hashes(entry)
    except Exception as exc:
        return False, f"hash computation failed: {exc}"
    if entry["self_sha256"] != expected_self:
        return False, "self_sha256 mismatch"
    if entry["chain_hash"] != expected_chain:
        return False, "chain_hash mismatch"
    return True, "ok"


def verify_snapshot_entry_integrity(
    snap: Any,
    *,
    expected_namespace: Optional[str] = None,
    expected_key: Optional[str] = None,
    expected_kv_chain_hash: Optional[str] = None,
) -> tuple[bool, str]:
    """Validate independent snapshot State index (`ucm-di-snapshot-v1`)."""
    if not isinstance(snap, dict):
        return False, "snapshot index is not a JSON object"
    if snap.get("schema") != SNAPSHOT_SCHEMA_VERSION:
        return False, f"unexpected snapshot schema {snap.get('schema')!r}"
    required = (
        "key",
        "namespace",
        "tenant",
        "snapshot_boundary",
        "kv_chain_hash",
        "state",
        "self_sha256",
        "created_at",
    )
    for field_name in required:
        if field_name not in snap:
            return False, f"missing snapshot field {field_name!r}"
    if expected_namespace is not None and snap["namespace"] != expected_namespace:
        return False, "snapshot namespace mismatch"
    if expected_key is not None and snap["key"] != expected_key:
        return False, "snapshot key mismatch"
    if expected_kv_chain_hash is not None and snap["kv_chain_hash"] != expected_kv_chain_hash:
        return False, "snapshot kv_chain_hash mismatch"
    if not isinstance(snap.get("snapshot_boundary"), int) or snap["snapshot_boundary"] <= 0 or snap["snapshot_boundary"] % 128 != 0:
        return False, f"invalid snapshot_boundary: {snap.get('snapshot_boundary')!r}"
    st_meta = snap["state"]
    if not isinstance(st_meta, dict) or not all(k in st_meta for k in ("file", "size", "algo", "tag")):
        return False, "malformed state metadata"
    if not is_safe_blob_relpath(st_meta.get("file"), "state"):
        return False, f"unsafe state blob path: {st_meta.get('file')!r}"
    try:
        expected_self = compute_snapshot_self_hash(snap)
    except Exception as exc:
        return False, f"snapshot hash computation failed: {exc}"
    if snap["self_sha256"] != expected_self:
        return False, "snapshot self_sha256 mismatch"
    return True, "ok"


class PrefixBackend(ABC):
    """Adapter-owned abstract storage backend for DeepInfer KV blocks + Snapshot States."""

    @abstractmethod
    def put_block(
        self,
        *,
        namespace: str,
        tenant_id: str,
        key: str,
        block_index: int,
        prefix_hash: str,
        parent_key: str,
        parent_chain_hash: str,
        kv_bytes: bytes,
        kv_format_version: str = KV_FORMAT_VERSION,
    ) -> tuple[PublishResult, Optional[dict[str, Any]], int]:
        """Persist immutable KV block. Returns (PublishResult, index_entry, l2_kv_written_bytes)."""
        ...

    @abstractmethod
    def put_snapshot(
        self,
        *,
        namespace: str,
        tenant_id: str,
        key: str,
        snapshot_boundary: int,
        kv_chain_hash: str,
        state_bytes: bytes,
    ) -> tuple[PublishResult, Optional[dict[str, Any]], int]:
        """Persist independent snapshot State. Returns (PublishResult, snapshot_entry, l2_state_written_bytes)."""
        ...

    @abstractmethod
    def get_block(
        self,
        *,
        namespace: str,
        key: str,
        bypass_l1: bool = False,
        read_kv: bool = True,
    ) -> BlockReadResult:
        ...

    @abstractmethod
    def get_snapshot(
        self,
        *,
        namespace: str,
        key: str,
        expected_kv_chain_hash: Optional[str] = None,
        bypass_l1: bool = False,
        read_state: bool = True,
    ) -> SnapshotReadResult:
        ...

    @abstractmethod
    def get_index(self, *, namespace: str, key: str) -> Optional[dict[str, Any]]:
        ...

    @abstractmethod
    def get_snapshot_index(self, *, namespace: str, key: str) -> Optional[dict[str, Any]]:
        ...

    @abstractmethod
    def quarantine_block(self, *, namespace: str, key: str, reason: str = "") -> None:
        ...

    @abstractmethod
    def quarantine_snapshot(self, *, namespace: str, key: str, reason: str = "") -> None:
        ...

    @abstractmethod
    def used_bytes(self, namespace: Optional[str] = None) -> int:
        ...

    @abstractmethod
    def clear_l1(self) -> None:
        ...


class PosixBlockStore(PrefixBackend):
    """Strict crash-safe POSIX block + decoupled Snapshot store (FR-03 / Appendix B.1-B.5)."""

    def __init__(
        self,
        root: str | Path,
        *,
        checksum_algo: str = "crc32c",
        allow_plaintext: bool = True,
        crash_hook: Optional[Callable[[str, dict[str, Any]], None]] = None,
        write_delay_s: float = 0.0,
        read_delay_s: float = 0.0,
    ) -> None:
        if not allow_plaintext:
            raise SpiError(
                ERR_ALLOW_PLAINTEXT_BLOCKED,
                "PosixBlockStore refuses initialization when allow_plaintext=false (no encryption in Phase 1-3).",
                fail_closed=True,
            )
        require_checksum_algo_available(checksum_algo)
        self.root = Path(root)
        self.checksum_algo = checksum_algo
        self.allow_plaintext = allow_plaintext
        self._crash_hook = crash_hook
        self.write_delay_s = write_delay_s
        self.read_delay_s = read_delay_s
        self._lock = threading.RLock()
        self.platform_info: dict[str, Any] = {
            "os": "Windows" if IS_WINDOWS else "POSIX",
            "dir_fsync_supported": not IS_WINDOWS,
            "posix_mode_0700_supported": not IS_WINDOWS,
            "o_direct_supported": not IS_WINDOWS,
        }
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            _chmod_safe(self.root, 0o700)
        except OSError as exc:
            raise SpiError(
                ERR_STORAGE_UNAVAILABLE,
                f"Cannot create/access store root {self.root}: {exc}",
                fail_closed=False,
            ) from exc

    def _trigger_crash(self, point: str, ctx: Optional[dict[str, Any]] = None) -> None:
        if self._crash_hook is not None:
            self._crash_hook(point, ctx or {})
        env_point = os.environ.get("UCM_CRASH_INJECT_POINT")
        if env_point and env_point == point:
            target_key = os.environ.get("UCM_CRASH_INJECT_KEY")
            target_idx = os.environ.get("UCM_CRASH_INJECT_BLOCK_INDEX")
            info = ctx or {}
            if target_key and info.get("key") != target_key:
                return
            if target_idx is not None and str(info.get("block_index")) != target_idx:
                return
            os._exit(9)

    def namespace_dir(self, namespace: str) -> Path:
        return self.root / namespace

    def _ensure_namespace_dirs(self, namespace: str, shard: str) -> tuple[Path, Path, Path, Path, Path, Path]:
        ns_dir = self.namespace_dir(namespace)
        kv_dir = ns_dir / "kv" / shard
        state_dir = ns_dir / "state" / shard
        index_dir = ns_dir / "index"
        snap_dir = ns_dir / "snapshots"
        tmp_dir = ns_dir / "tmp"
        for d in (ns_dir, ns_dir / "kv", kv_dir, ns_dir / "state", state_dir, index_dir, snap_dir, tmp_dir):
            d.mkdir(parents=True, exist_ok=True)
            _chmod_safe(d, 0o700)
        return ns_dir, kv_dir, state_dir, index_dir, snap_dir, tmp_dir

    @staticmethod
    def _shard_for_key(key: str) -> str:
        if key.startswith("k-") and len(key) >= 4:
            return key[2:4]
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:2]

    def _write_blob_strict(
        self,
        *,
        data: bytes,
        tmp_dir: Path,
        target_dir: Path,
        blob_id: str,
        kind: str,
        crash_ctx: dict[str, Any],
    ) -> Path:
        tmp_path = tmp_dir / f"{blob_id}.{kind}.tmp"
        final_path = target_dir / f"{blob_id}.bin"
        open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(str(tmp_path), open_flags, 0o600)
        try:
            view = memoryview(data)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("short write")
                written += n
            if kind == "kv":
                self._trigger_crash("before_data_fsync", crash_ctx)
            else:
                self._trigger_crash("before_state_fsync", crash_ctx)
            os.fsync(fd)
            if kind == "kv":
                self._trigger_crash("after_data_fsync", crash_ctx)
            else:
                self._trigger_crash("after_state_fsync", crash_ctx)
        finally:
            os.close(fd)
        _chmod_safe(tmp_path, 0o600)
        if kind == "kv":
            self._trigger_crash("before_data_rename", crash_ctx)
        else:
            self._trigger_crash("before_state_rename", crash_ctx)
        os.replace(tmp_path, final_path)
        _chmod_safe(final_path, 0o600)
        if kind == "kv":
            self._trigger_crash("after_data_rename", crash_ctx)
            self._trigger_crash("before_data_dir_fsync", crash_ctx)
            _fsync_dir(target_dir)
            self._trigger_crash("after_data_dir_fsync", crash_ctx)
        else:
            self._trigger_crash("after_state_rename", crash_ctx)
            self._trigger_crash("before_state_dir_fsync", crash_ctx)
            _fsync_dir(target_dir)
            self._trigger_crash("after_state_dir_fsync", crash_ctx)
        return final_path

    def _safe_unlink(self, path: Optional[Path]) -> None:
        if path is None:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def _write_index_file_strict(
        self,
        *,
        target_dir: Path,
        key: str,
        blob_id: str,
        payload: bytes,
        fsync_point: str,
        before_link_point: str,
        after_link_point: str,
        before_dir_fsync_point: str,
        after_dir_fsync_point: str,
        crash_ctx: dict[str, Any],
    ) -> tuple[bool, Optional[Path]]:
        """Write tmp index -> fsync -> os.link -> unlink tmp -> fsync dir.

        Returns (linked_new: bool, None) where linked_new=False means EEXIST.
        """
        tmp_path = target_dir / f".{key}.{blob_id}.tmp"
        final_path = target_dir / key
        open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(str(tmp_path), open_flags, 0o600)
        try:
            view = memoryview(payload)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("short index write")
                written += n
            self._trigger_crash(fsync_point, crash_ctx)
            os.fsync(fd)
        finally:
            os.close(fd)
        _chmod_safe(tmp_path, 0o600)

        self._trigger_crash(before_link_point, crash_ctx)
        try:
            os.link(str(tmp_path), str(final_path))
        except FileExistsError:
            self._safe_unlink(tmp_path)
            return False, None

        self._trigger_crash(after_link_point, crash_ctx)
        self._safe_unlink(tmp_path)
        self._trigger_crash(before_dir_fsync_point, crash_ctx)
        _fsync_dir(target_dir)
        self._trigger_crash(after_dir_fsync_point, crash_ctx)
        return True, final_path

    def put_block(
        self,
        *,
        namespace: str,
        tenant_id: str,
        key: str,
        block_index: int,
        prefix_hash: str,
        parent_key: str,
        parent_chain_hash: str,
        kv_bytes: bytes,
        kv_format_version: str = KV_FORMAT_VERSION,
    ) -> tuple[PublishResult, Optional[dict[str, Any]], int]:
        if self.write_delay_s > 0:
            time.sleep(self.write_delay_s)

        shard = self._shard_for_key(key)
        try:
            ns_dir, kv_dir, _state_dir, index_dir, _snap_dir, tmp_dir = self._ensure_namespace_dirs(namespace, shard)
        except OSError as exc:
            raise SpiError(ERR_STORAGE_UNAVAILABLE, f"Store directory error: {exc}", fail_closed=False) from exc

        blob_id = uuid.uuid4().hex
        crash_ctx = {"namespace": namespace, "key": key, "block_index": block_index}
        kv_final: Optional[Path] = None
        linked_committed = False

        try:
            kv_final = self._write_blob_strict(
                data=kv_bytes,
                tmp_dir=tmp_dir,
                target_dir=kv_dir,
                blob_id=blob_id,
                kind="kv",
                crash_ctx=crash_ctx,
            )
            if not kv_final.is_file():
                return PublishResult(status="error", key=key, code=ERR_STORAGE_UNAVAILABLE), None, 0
            kv_meta = {
                "file": kv_final.relative_to(ns_dir).as_posix(),
                "size": len(kv_bytes),
                "algo": self.checksum_algo,
                "tag": compute_checksum(kv_bytes, self.checksum_algo),
            }
            entry: dict[str, Any] = {
                "schema": INDEX_SCHEMA_VERSION,
                "key": key,
                "namespace": namespace,
                "tenant": tenant_id,
                "block_index": int(block_index),
                "prefix_hash": prefix_hash,
                "kv": kv_meta,
                "parent_key": parent_key,
                "parent_chain_hash": parent_chain_hash,
                "kv_format_version": kv_format_version,
                "created_at": round(time.time(), 6),
            }
            self_sha, chain_sha = compute_index_hashes(entry)
            entry["self_sha256"] = self_sha
            entry["chain_hash"] = chain_sha

            linked_new, _ = self._write_index_file_strict(
                target_dir=index_dir,
                key=key,
                blob_id=blob_id,
                payload=canonical_json(entry),
                fsync_point="before_index_fsync",
                before_link_point="before_index_link",
                after_link_point="after_index_link",
                before_dir_fsync_point="before_index_dir_fsync",
                after_dir_fsync_point="after_index_dir_fsync",
                crash_ctx=crash_ctx,
            )
            linked_committed = linked_new
            if not linked_new:
                # Concurrent write or idempotent re-write: clean redundant KV blob & verify existing
                self._safe_unlink(kv_final)
                existing = self.get_block(namespace=namespace, key=key, bypass_l1=True, read_kv=True)
                if existing.found and not existing.index_corrupt and not existing.kv_corrupt and existing.index is not None:
                    return PublishResult(status="ok", key=key, code=None), existing.index, 0
                # Corrupt existing entry on conflict -> quarantine per B.5.3
                if existing.found and (existing.index_corrupt or existing.kv_corrupt):
                    self.quarantine_block(namespace=namespace, key=key, reason="corrupt_on_conflict")
                return PublishResult(status="conflict", key=key, code=ERR_INDEX_CONFLICT), None, 0

            return PublishResult(status="ok", key=key, code=None), entry, len(kv_bytes)
        except OSError:
            if not linked_committed:
                self._safe_unlink(kv_final)
            return PublishResult(status="error", key=key, code=ERR_STORAGE_UNAVAILABLE), None, 0

    def put_snapshot(
        self,
        *,
        namespace: str,
        tenant_id: str,
        key: str,
        snapshot_boundary: int,
        kv_chain_hash: str,
        state_bytes: bytes,
    ) -> tuple[PublishResult, Optional[dict[str, Any]], int]:
        if self.write_delay_s > 0:
            time.sleep(self.write_delay_s)

        if not isinstance(snapshot_boundary, int) or snapshot_boundary <= 0 or snapshot_boundary % 128 != 0:
            return PublishResult(status="conflict", key=key, code=ERR_INDEX_CONFLICT), None, 0

        kv_idx = self.get_index(namespace=namespace, key=key)
        if kv_idx is None or kv_idx.get("chain_hash") != kv_chain_hash:
            return PublishResult(status="conflict", key=key, code=ERR_INDEX_CONFLICT), None, 0

        shard = self._shard_for_key(key)
        try:
            ns_dir, _kv_dir, state_dir, _index_dir, snap_dir, tmp_dir = self._ensure_namespace_dirs(namespace, shard)
        except OSError as exc:
            raise SpiError(ERR_STORAGE_UNAVAILABLE, f"Store directory error: {exc}", fail_closed=False) from exc

        blob_id = uuid.uuid4().hex
        crash_ctx = {
            "namespace": namespace,
            "key": key,
            "block_index": (snapshot_boundary // 128) - 1,
            "snapshot_boundary": int(snapshot_boundary),
        }
        state_final: Optional[Path] = None
        linked_committed = False

        try:
            state_final = self._write_blob_strict(
                data=state_bytes,
                tmp_dir=tmp_dir,
                target_dir=state_dir,
                blob_id=blob_id,
                kind="state",
                crash_ctx=crash_ctx,
            )
            if not state_final.is_file():
                return PublishResult(status="error", key=key, code=ERR_STORAGE_UNAVAILABLE), None, 0
            st_meta = {
                "file": state_final.relative_to(ns_dir).as_posix(),
                "size": len(state_bytes),
                "algo": self.checksum_algo,
                "tag": compute_checksum(state_bytes, self.checksum_algo),
            }
            snap_entry: dict[str, Any] = {
                "schema": SNAPSHOT_SCHEMA_VERSION,
                "key": key,
                "namespace": namespace,
                "tenant": tenant_id,
                "snapshot_boundary": int(snapshot_boundary),
                "kv_chain_hash": kv_chain_hash,
                "state": st_meta,
                "created_at": round(time.time(), 6),
            }
            snap_entry["self_sha256"] = compute_snapshot_self_hash(snap_entry)

            linked_new, _ = self._write_index_file_strict(
                target_dir=snap_dir,
                key=key,
                blob_id=blob_id,
                payload=canonical_json(snap_entry),
                fsync_point="before_snapshot_fsync",
                before_link_point="before_snapshot_link",
                after_link_point="after_snapshot_link",
                before_dir_fsync_point="before_snapshot_dir_fsync",
                after_dir_fsync_point="after_snapshot_dir_fsync",
                crash_ctx=crash_ctx,
            )
            linked_committed = linked_new
            if not linked_new:
                # Concurrent snapshot publish: clean redundant state blob & verify existing snapshot
                self._safe_unlink(state_final)
                existing = self.get_snapshot(
                    namespace=namespace,
                    key=key,
                    expected_kv_chain_hash=kv_chain_hash,
                    bypass_l1=True,
                    read_state=True,
                )
                if (
                    existing.found
                    and not existing.index_corrupt
                    and not existing.state_corrupt
                    and existing.snapshot_index is not None
                ):
                    return PublishResult(status="ok", key=key, code=None), existing.snapshot_index, 0
                if existing.found and (existing.index_corrupt or existing.state_corrupt):
                    self.quarantine_snapshot(namespace=namespace, key=key, reason="corrupt_on_conflict")
                return PublishResult(status="conflict", key=key, code=ERR_INDEX_CONFLICT), None, 0

            return PublishResult(status="ok", key=key, code=None), snap_entry, len(state_bytes)
        except OSError:
            if not linked_committed:
                self._safe_unlink(state_final)
            return PublishResult(status="error", key=key, code=ERR_STORAGE_UNAVAILABLE), None, 0

    def get_index(self, *, namespace: str, key: str) -> Optional[dict[str, Any]]:
        idx_path = self.namespace_dir(namespace) / "index" / key
        if not idx_path.is_file():
            return None
        try:
            entry = json.loads(idx_path.read_bytes().decode("utf-8"))
        except Exception:
            return None
        ok, _ = verify_index_entry_integrity(entry, expected_namespace=namespace, expected_key=key)
        return entry if ok else None

    def get_snapshot_index(self, *, namespace: str, key: str) -> Optional[dict[str, Any]]:
        snap_path = self.namespace_dir(namespace) / "snapshots" / key
        if not snap_path.is_file():
            return None
        try:
            snap = json.loads(snap_path.read_bytes().decode("utf-8"))
        except Exception:
            return None
        ok, _ = verify_snapshot_entry_integrity(snap, expected_namespace=namespace, expected_key=key)
        return snap if ok else None

    def get_block(
        self,
        *,
        namespace: str,
        key: str,
        bypass_l1: bool = False,
        read_kv: bool = True,
    ) -> BlockReadResult:
        if self.read_delay_s > 0:
            time.sleep(self.read_delay_s)

        ns_dir = self.namespace_dir(namespace)
        idx_path = ns_dir / "index" / key
        if not idx_path.is_file():
            return BlockReadResult(found=False, key=key, tier="miss", detail="index not found")

        try:
            entry = json.loads(idx_path.read_bytes().decode("utf-8"))
        except Exception as exc:
            return BlockReadResult(found=True, key=key, tier="l2", index_corrupt=True, detail=f"index json corrupt: {exc}")

        ok, reason = verify_index_entry_integrity(entry, expected_namespace=namespace, expected_key=key)
        if not ok:
            return BlockReadResult(
                found=True,
                key=key,
                tier="l2",
                index=entry if isinstance(entry, dict) else None,
                index_corrupt=True,
                detail=f"index integrity failed: {reason}",
            )

        kv_bytes: Optional[bytes] = None
        kv_corrupt = False
        l2_kv_read = 0
        detail = "ok"

        if read_kv:
            kv_meta = entry["kv"]
            kv_path = resolve_contained_blob_path(ns_dir, kv_meta["file"], "kv")
            if kv_path is None:
                kv_corrupt = True
                detail = f"kv blob path outside namespace: {kv_meta['file']}"
            elif not kv_path.is_file():
                kv_corrupt = True
                detail = f"kv blob missing: {kv_meta['file']}"
            else:
                try:
                    kv_bytes = kv_path.read_bytes()
                    l2_kv_read = len(kv_bytes)
                    if len(kv_bytes) != kv_meta.get("size"):
                        kv_corrupt = True
                        detail = "kv size mismatch"
                    elif not verify_checksum(kv_bytes, kv_meta["algo"], kv_meta["tag"]):
                        kv_corrupt = True
                        detail = f"kv checksum mismatch ({kv_meta['algo']})"
                except Exception as exc:
                    kv_corrupt = True
                    detail = f"kv read error: {exc}"

        return BlockReadResult(
            found=True,
            key=key,
            tier="l2",
            index=entry,
            kv_bytes=None if kv_corrupt else kv_bytes,
            kv_corrupt=kv_corrupt,
            index_corrupt=False,
            l2_kv_read_bytes=l2_kv_read,
            detail=detail,
        )

    def get_snapshot(
        self,
        *,
        namespace: str,
        key: str,
        expected_kv_chain_hash: Optional[str] = None,
        bypass_l1: bool = False,
        read_state: bool = True,
    ) -> SnapshotReadResult:
        if self.read_delay_s > 0:
            time.sleep(self.read_delay_s)

        ns_dir = self.namespace_dir(namespace)
        snap_path = ns_dir / "snapshots" / key
        if not snap_path.is_file():
            return SnapshotReadResult(found=False, key=key, tier="miss", detail="snapshot not found")

        try:
            snap = json.loads(snap_path.read_bytes().decode("utf-8"))
        except Exception as exc:
            return SnapshotReadResult(found=True, key=key, tier="l2", index_corrupt=True, detail=f"snapshot json corrupt: {exc}")

        ok, reason = verify_snapshot_entry_integrity(
            snap,
            expected_namespace=namespace,
            expected_key=key,
            expected_kv_chain_hash=expected_kv_chain_hash,
        )
        if not ok:
            return SnapshotReadResult(
                found=True,
                key=key,
                tier="l2",
                snapshot_index=snap if isinstance(snap, dict) else None,
                index_corrupt=True,
                detail=f"snapshot integrity failed: {reason}",
            )

        state_bytes: Optional[bytes] = None
        state_corrupt = False
        l2_state_read = 0
        detail = "ok"

        if read_state:
            st_meta = snap["state"]
            st_path = resolve_contained_blob_path(ns_dir, st_meta["file"], "state")
            if st_path is None:
                state_corrupt = True
                detail = f"state blob path outside namespace: {st_meta['file']}"
            elif not st_path.is_file():
                state_corrupt = True
                detail = f"state blob missing: {st_meta['file']}"
            else:
                try:
                    state_bytes = st_path.read_bytes()
                    l2_state_read = len(state_bytes)
                    if len(state_bytes) != st_meta.get("size"):
                        state_corrupt = True
                        detail = "state size mismatch"
                    elif not verify_checksum(state_bytes, st_meta["algo"], st_meta["tag"]):
                        state_corrupt = True
                        detail = f"state checksum mismatch ({st_meta['algo']})"
                except Exception as exc:
                    state_corrupt = True
                    detail = f"state read error: {exc}"

        return SnapshotReadResult(
            found=True,
            key=key,
            tier="l2",
            snapshot_index=snap,
            state_bytes=None if state_corrupt else state_bytes,
            state_corrupt=state_corrupt,
            index_corrupt=False,
            l2_state_read_bytes=l2_state_read,
            detail=detail,
        )

    def _quarantine_file(self, ns_dir: Path, src_path: Path, prefix: str) -> None:
        if not src_path.is_file():
            return
        q_dir = ns_dir / "quarantine"
        try:
            q_dir.mkdir(parents=True, exist_ok=True)
            _chmod_safe(q_dir, 0o700)
            dst = q_dir / f"{prefix}.{src_path.name}.{uuid.uuid4().hex[:8]}.bad"
            os.replace(src_path, dst)
            _fsync_dir(src_path.parent)
        except OSError:
            self._safe_unlink(src_path)

    def quarantine_block(self, *, namespace: str, key: str, reason: str = "") -> None:
        ns_dir = self.namespace_dir(namespace)
        self._quarantine_file(ns_dir, ns_dir / "index" / key, "idx")

    def quarantine_snapshot(self, *, namespace: str, key: str, reason: str = "") -> None:
        """Isolate ONLY `snapshots/<key>` without touching valid `index/<key>` (Appendix B.1/B.5)."""
        ns_dir = self.namespace_dir(namespace)
        self._quarantine_file(ns_dir, ns_dir / "snapshots" / key, "snap")

    def used_bytes(self, namespace: Optional[str] = None) -> int:
        base = self.namespace_dir(namespace) if namespace else self.root
        if not base.exists():
            return 0
        total = 0
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d != "quarantine"]
            for fname in filenames:
                p = Path(dirpath) / fname
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def clear_l1(self) -> None:
        return None


class DramBackend:
    """In-process byte-bounded LRU DRAM cache with split KV & State slots (FR-03.6 / B.5).

    Slot keys are `(namespace, key, kind)` where `kind` is `"kv"` or `"state"`.
    """

    def __init__(self, capacity_bytes: int) -> None:
        self.capacity_bytes = max(0, int(capacity_bytes))
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[str, str, str], tuple[dict[str, Any], bytes, int]] = OrderedDict()
        self._used_bytes = 0
        self.evictions = 0

    def get(self, namespace: str, key: str, kind: str) -> Optional[tuple[dict[str, Any], bytes]]:
        if self.capacity_bytes <= 0:
            return None
        slot = (namespace, key, kind)
        with self._lock:
            item = self._entries.get(slot)
            if item is None:
                return None
            self._entries.move_to_end(slot)
            return item[0], item[1]

    def put(self, namespace: str, key: str, kind: str, meta_entry: dict[str, Any], payload: bytes) -> None:
        if self.capacity_bytes <= 0:
            return
        size = len(payload)
        if size > self.capacity_bytes:
            return
        slot = (namespace, key, kind)
        with self._lock:
            old = self._entries.pop(slot, None)
            if old is not None:
                self._used_bytes -= old[2]
            while self._used_bytes + size > self.capacity_bytes and self._entries:
                _, evicted = self._entries.popitem(last=False)
                self._used_bytes -= evicted[2]
                self.evictions += 1
            self._entries[slot] = (meta_entry, payload, size)
            self._used_bytes += size

    def remove(self, namespace: str, key: str, kind: Optional[str] = None) -> None:
        kinds = ("kv", "state") if kind is None else (kind,)
        with self._lock:
            for k in kinds:
                old = self._entries.pop((namespace, key, k), None)
                if old is not None:
                    self._used_bytes -= old[2]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._used_bytes = 0

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class TieredBackend(PrefixBackend):
    """L1 split-slot DRAM + L2 POSIX write-through tiered PrefixBackend (FR-03.6 / B.5)."""

    def __init__(self, l2: PosixBlockStore, l1_capacity_bytes: int) -> None:
        self.l2 = l2
        self.l1 = DramBackend(capacity_bytes=l1_capacity_bytes)

    def put_block(
        self,
        *,
        namespace: str,
        tenant_id: str,
        key: str,
        block_index: int,
        prefix_hash: str,
        parent_key: str,
        parent_chain_hash: str,
        kv_bytes: bytes,
        kv_format_version: str = KV_FORMAT_VERSION,
    ) -> tuple[PublishResult, Optional[dict[str, Any]], int]:
        # Commit to L2 first so L1 never exposes unlinked/uncommitted KV data
        res, entry, kv_w = self.l2.put_block(
            namespace=namespace,
            tenant_id=tenant_id,
            key=key,
            block_index=block_index,
            prefix_hash=prefix_hash,
            parent_key=parent_key,
            parent_chain_hash=parent_chain_hash,
            kv_bytes=kv_bytes,
            kv_format_version=kv_format_version,
        )
        if res.status == "ok" and entry is not None:
            if kv_w > 0:
                self.l1.put(namespace, key, "kv", entry, kv_bytes)
            elif self.l1.get(namespace, key, "kv") is None:
                # EEXIST idempotent hit: backfill L1 from verified L2 copy
                existing = self.l2.get_block(namespace=namespace, key=key, bypass_l1=True, read_kv=True)
                if existing.found and not existing.index_corrupt and not existing.kv_corrupt and existing.kv_bytes is not None:
                    self.l1.put(namespace, key, "kv", entry, existing.kv_bytes)
        return res, entry, kv_w

    def put_snapshot(
        self,
        *,
        namespace: str,
        tenant_id: str,
        key: str,
        snapshot_boundary: int,
        kv_chain_hash: str,
        state_bytes: bytes,
    ) -> tuple[PublishResult, Optional[dict[str, Any]], int]:
        # Commit to L2 first, then populate L1 state slot (never affects L1 kv slot)
        res, snap_entry, st_w = self.l2.put_snapshot(
            namespace=namespace,
            tenant_id=tenant_id,
            key=key,
            snapshot_boundary=snapshot_boundary,
            kv_chain_hash=kv_chain_hash,
            state_bytes=state_bytes,
        )
        if res.status == "ok" and snap_entry is not None:
            if st_w > 0:
                self.l1.put(namespace, key, "state", snap_entry, state_bytes)
            elif self.l1.get(namespace, key, "state") is None:
                existing = self.l2.get_snapshot(
                    namespace=namespace,
                    key=key,
                    expected_kv_chain_hash=kv_chain_hash,
                    bypass_l1=True,
                    read_state=True,
                )
                if existing.found and not existing.index_corrupt and not existing.state_corrupt and existing.state_bytes is not None:
                    self.l1.put(namespace, key, "state", snap_entry, existing.state_bytes)
        return res, snap_entry, st_w

    def get_block(
        self,
        *,
        namespace: str,
        key: str,
        bypass_l1: bool = False,
        read_kv: bool = True,
    ) -> BlockReadResult:
        if not bypass_l1:
            hit = self.l1.get(namespace, key, "kv")
            if hit is not None:
                entry, kv_bytes = hit
                return BlockReadResult(
                    found=True,
                    key=key,
                    tier="l1",
                    index=entry,
                    kv_bytes=kv_bytes if read_kv else None,
                    kv_corrupt=False,
                    index_corrupt=False,
                    l2_kv_read_bytes=0,
                    detail="l1 hit",
                )

        l2_res = self.l2.get_block(namespace=namespace, key=key, bypass_l1=bypass_l1, read_kv=read_kv)
        if (
            l2_res.found
            and not l2_res.index_corrupt
            and not l2_res.kv_corrupt
            and l2_res.index is not None
            and l2_res.kv_bytes is not None
            and not bypass_l1
        ):
            self.l1.put(namespace, key, "kv", l2_res.index, l2_res.kv_bytes)
        return l2_res

    def get_snapshot(
        self,
        *,
        namespace: str,
        key: str,
        expected_kv_chain_hash: Optional[str] = None,
        bypass_l1: bool = False,
        read_state: bool = True,
    ) -> SnapshotReadResult:
        if not bypass_l1:
            hit = self.l1.get(namespace, key, "state")
            if hit is not None:
                snap_entry, state_bytes = hit
                if expected_kv_chain_hash is None or snap_entry.get("kv_chain_hash") == expected_kv_chain_hash:
                    return SnapshotReadResult(
                        found=True,
                        key=key,
                        tier="l1",
                        snapshot_index=snap_entry,
                        state_bytes=state_bytes if read_state else None,
                        state_corrupt=False,
                        index_corrupt=False,
                        l2_state_read_bytes=0,
                        detail="l1 hit",
                    )

        l2_res = self.l2.get_snapshot(
            namespace=namespace,
            key=key,
            expected_kv_chain_hash=expected_kv_chain_hash,
            bypass_l1=bypass_l1,
            read_state=read_state,
        )
        if (
            l2_res.found
            and not l2_res.index_corrupt
            and not l2_res.state_corrupt
            and l2_res.snapshot_index is not None
            and l2_res.state_bytes is not None
            and not bypass_l1
        ):
            self.l1.put(namespace, key, "state", l2_res.snapshot_index, l2_res.state_bytes)
        return l2_res

    def get_index(self, *, namespace: str, key: str) -> Optional[dict[str, Any]]:
        hit = self.l1.get(namespace, key, "kv")
        if hit is not None:
            return hit[0]
        return self.l2.get_index(namespace=namespace, key=key)

    def get_snapshot_index(self, *, namespace: str, key: str) -> Optional[dict[str, Any]]:
        hit = self.l1.get(namespace, key, "state")
        if hit is not None:
            return hit[0]
        return self.l2.get_snapshot_index(namespace=namespace, key=key)

    def quarantine_block(self, *, namespace: str, key: str, reason: str = "") -> None:
        self.l1.remove(namespace, key, kind="kv")
        self.l2.quarantine_block(namespace=namespace, key=key, reason=reason)

    def quarantine_snapshot(self, *, namespace: str, key: str, reason: str = "") -> None:
        # Evict ONLY the L1 state slot, preserving valid L1 KV block
        self.l1.remove(namespace, key, kind="state")
        self.l2.quarantine_snapshot(namespace=namespace, key=key, reason=reason)

    def used_bytes(self, namespace: Optional[str] = None) -> int:
        return self.l2.used_bytes(namespace=namespace)

    def clear_l1(self) -> None:
        self.l1.clear()
