"""Startup crash recovery & self-healing for PosixBlockStore (FR-03.5 / Appendix B.5 / U-P1-06).

Decoupled recovery rules (`index/<key>` + `snapshots/<key>`):
1. Clean expired orphan `.tmp` files in `tmp/`, `index/`, `snapshots/` (age >= `orphan_tmp_ttl_s`; 0 cleans all).
2. Validate every KV index in `index/`: JSON parse, `self_sha256`, `chain_hash`, KV blob existence/size/checksum.
3. Validate KV parent chain from block 0 (`parent_key == ""` and `parent_chain_hash == sha256(namespace)`) outward.
   Any broken/corrupt KV index and its downstream children are quarantined.
4. Validate every Snapshot index in `snapshots/`: JSON parse, `self_sha256`, corresponding `index/<key>` MUST survive
   step 3 AND `kv_chain_hash == index/<key>.chain_hash`, State blob existence/size/checksum.
   Any dangling or corrupt `snapshots/<key>` is quarantined WITHOUT harming valid KV blocks!
5. Clean unreferenced blobs in `kv/` (not referenced by surviving `index/`) and `state/` (not referenced by surviving `snapshots/`).
6. Preserve all valid snapshots AND valid KV-only tail blocks (never delete valid committed data).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ucm.integration.deepinfer.ucm_checksum import verify_checksum
from ucm.integration.deepinfer.ucm_store import (
    PosixBlockStore,
    resolve_contained_blob_path,
    root_parent_chain_hash,
    verify_index_entry_integrity,
    verify_snapshot_entry_integrity,
)


@dataclass
class RecoveryReport:
    namespace: str
    removed_tmp_files: int = 0
    removed_broken_indexes: int = 0
    removed_broken_snapshots: int = 0
    removed_unreferenced_blobs: int = 0
    corrupt_kv_blocks: int = 0
    corrupt_state_blocks: int = 0
    valid_blocks: int = 0
    valid_snapshots: int = 0

    @property
    def total_recovered_orphans(self) -> int:
        return (
            self.removed_tmp_files
            + self.removed_broken_indexes
            + self.removed_broken_snapshots
            + self.removed_unreferenced_blobs
        )


def recover_namespace(
    store: PosixBlockStore,
    namespace: str,
    *,
    orphan_tmp_ttl_s: float = 3600.0,
    unreferenced_blob_ttl_s: Optional[float] = None,
    now: Optional[float] = None,
    verify_blob_checksums: bool = True,
) -> RecoveryReport:
    """Run startup recovery on a single namespace directory.

    `unreferenced_blob_ttl_s` defaults to `orphan_tmp_ttl_s` so active writers'
    freshly renamed (not-yet-linked) blobs are protected by a grace period.
    Pass `0.0` (e.g. cold startup recovery test after crash) to sweep immediately.
    """
    report = RecoveryReport(namespace=namespace)
    ns_dir = store.namespace_dir(namespace)
    if not ns_dir.is_dir():
        return report

    blob_ttl_s = orphan_tmp_ttl_s if unreferenced_blob_ttl_s is None else unreferenced_blob_ttl_s
    cur_time = time.time() if now is None else now
    index_dir = ns_dir / "index"
    snap_dir = ns_dir / "snapshots"
    tmp_dir = ns_dir / "tmp"

    # 1. Clean expired orphan .tmp files across tmp/, index/, snapshots/
    for search_dir in (tmp_dir, index_dir, snap_dir):
        if not search_dir.is_dir():
            continue
        for p in list(search_dir.iterdir()):
            if not p.is_file():
                continue
            if p.name.endswith(".tmp"):
                try:
                    age = cur_time - p.stat().st_mtime
                    if orphan_tmp_ttl_s <= 0 or age >= orphan_tmp_ttl_s:
                        p.unlink(missing_ok=True)
                        report.removed_tmp_files += 1
                except OSError:
                    pass

    # 2. Validate committed KV block indexes
    valid_entries: dict[str, dict[str, Any]] = {}
    bad_idx_keys: set[str] = set()
    if index_dir.is_dir():
        for p in sorted(index_dir.iterdir()):
            if not p.is_file() or p.name.endswith(".tmp") or p.name.startswith("."):
                continue
            key = p.name
            try:
                entry = json.loads(p.read_bytes().decode("utf-8"))
            except Exception:
                bad_idx_keys.add(key)
                continue
            ok, _ = verify_index_entry_integrity(entry, expected_namespace=namespace, expected_key=key)
            if not ok:
                bad_idx_keys.add(key)
                continue

            kv_meta = entry["kv"]
            kv_path = resolve_contained_blob_path(ns_dir, kv_meta["file"], "kv")
            if kv_path is None or not kv_path.is_file():
                bad_idx_keys.add(key)
                report.corrupt_kv_blocks += 1
                continue
            try:
                if kv_path.stat().st_size != kv_meta.get("size"):
                    bad_idx_keys.add(key)
                    report.corrupt_kv_blocks += 1
                    continue
                if verify_blob_checksums:
                    kv_data = kv_path.read_bytes()
                    if not verify_checksum(kv_data, kv_meta["algo"], kv_meta["tag"]):
                        bad_idx_keys.add(key)
                        report.corrupt_kv_blocks += 1
                        continue
            except Exception:
                bad_idx_keys.add(key)
                report.corrupt_kv_blocks += 1
                continue

            valid_entries[key] = entry

    # 3. Validate KV parent chain from root outward
    expected_root_parent = root_parent_chain_hash(namespace)
    changed = True
    while changed:
        changed = False
        for key in list(valid_entries.keys()):
            entry = valid_entries[key]
            bidx = entry["block_index"]
            if bidx == 0:
                if entry["parent_key"] != "" or entry["parent_chain_hash"] != expected_root_parent:
                    valid_entries.pop(key)
                    bad_idx_keys.add(key)
                    changed = True
            else:
                pkey = entry["parent_key"]
                parent = valid_entries.get(pkey)
                if (
                    parent is None
                    or parent["block_index"] != bidx - 1
                    or entry["parent_chain_hash"] != parent["chain_hash"]
                ):
                    valid_entries.pop(key)
                    bad_idx_keys.add(key)
                    changed = True

    for key in sorted(bad_idx_keys):
        store.quarantine_block(namespace=namespace, key=key, reason="startup_recovery")
        report.removed_broken_indexes += 1

    # 4. Validate independent Snapshot State indexes (`snapshots/<key>`)
    valid_snapshots: dict[str, dict[str, Any]] = {}
    bad_snap_keys: set[str] = set()
    if snap_dir.is_dir():
        for p in sorted(snap_dir.iterdir()):
            if not p.is_file() or p.name.endswith(".tmp") or p.name.startswith("."):
                continue
            key = p.name
            kv_entry = valid_entries.get(key)
            if kv_entry is None:
                # Dangling snapshot (referenced KV block missing/broken)
                bad_snap_keys.add(key)
                continue
            try:
                snap = json.loads(p.read_bytes().decode("utf-8"))
            except Exception:
                bad_snap_keys.add(key)
                report.corrupt_state_blocks += 1
                continue
            ok, _ = verify_snapshot_entry_integrity(
                snap,
                expected_namespace=namespace,
                expected_key=key,
                expected_kv_chain_hash=kv_entry["chain_hash"],
            )
            if not ok:
                bad_snap_keys.add(key)
                report.corrupt_state_blocks += 1
                continue

            st_meta = snap["state"]
            st_path = resolve_contained_blob_path(ns_dir, st_meta["file"], "state")
            if st_path is None or not st_path.is_file():
                bad_snap_keys.add(key)
                report.corrupt_state_blocks += 1
                continue
            try:
                if st_path.stat().st_size != st_meta.get("size"):
                    bad_snap_keys.add(key)
                    report.corrupt_state_blocks += 1
                    continue
                if verify_blob_checksums:
                    st_data = st_path.read_bytes()
                    if not verify_checksum(st_data, st_meta["algo"], st_meta["tag"]):
                        bad_snap_keys.add(key)
                        report.corrupt_state_blocks += 1
                        continue
            except Exception:
                bad_snap_keys.add(key)
                report.corrupt_state_blocks += 1
                continue

            valid_snapshots[key] = snap

    for key in sorted(bad_snap_keys):
        store.quarantine_snapshot(namespace=namespace, key=key, reason="startup_recovery")
        report.removed_broken_snapshots += 1

    # 5. Collect surviving blob references & remove unreferenced KV/State blobs
    referenced_kv: set[str] = {entry["kv"]["file"] for entry in valid_entries.values()}
    referenced_state: set[str] = {snap["state"]["file"] for snap in valid_snapshots.values()}
    report.valid_blocks = len(valid_entries)
    report.valid_snapshots = len(valid_snapshots)

    for sub, ref_set in (("kv", referenced_kv), ("state", referenced_state)):
        sub_dir = ns_dir / sub
        if not sub_dir.is_dir():
            continue
        for dirpath, _, filenames in os.walk(sub_dir):
            for fname in filenames:
                fpath = Path(dirpath) / fname
                rel = fpath.relative_to(ns_dir).as_posix()
                if rel not in ref_set:
                    try:
                        age = cur_time - fpath.stat().st_mtime
                        if blob_ttl_s <= 0 or age >= blob_ttl_s:
                            fpath.unlink(missing_ok=True)
                            report.removed_unreferenced_blobs += 1
                    except OSError:
                        pass

    return report


def recover_store(
    store: PosixBlockStore,
    *,
    orphan_tmp_ttl_s: float = 3600.0,
    unreferenced_blob_ttl_s: Optional[float] = None,
    now: Optional[float] = None,
    verify_blob_checksums: bool = True,
) -> list[RecoveryReport]:
    """Recover all `ns-*` namespaces under `store.root`."""
    reports: list[RecoveryReport] = []
    if not store.root.is_dir():
        return reports
    for entry in sorted(store.root.iterdir()):
        if entry.is_dir() and entry.name.startswith("ns-"):
            reports.append(
                recover_namespace(
                    store,
                    entry.name,
                    orphan_tmp_ttl_s=orphan_tmp_ttl_s,
                    unreferenced_blob_ttl_s=unreferenced_blob_ttl_s,
                    now=now,
                    verify_blob_checksums=verify_blob_checksums,
                )
            )
    return reports
