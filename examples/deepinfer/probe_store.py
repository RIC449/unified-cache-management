"""Multiprocess concurrent write & crash-point injection probe for PosixBlockStore (U-P1-05 / U-P1-06).

Verifies Appendix B.5 guarantees using real subprocesses (`os._exit(9)` crash injection):
1. Multiprocess concurrent writes to identical keys (KV blocks + Snapshot) converge cleanly
   via atomic `os.link` / `EEXIST` with zero corruption and zero orphan bloat.
2. Crash injection at every write-order stage followed by `recover_store()` leaves:
   - zero dangling `index/<key>` or `snapshots/<key>`
   - zero partial/corrupt committed blobs
   - all previously committed valid snapshots and KV-only tails intact.
3. On Windows, directory `fsync` crash points are explicitly recorded as `SKIP` with
   `allowed_skip_ref = "platform:windows-no-dir-fsync"`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from _bootstrap import ensure_paths

UCM_ROOT, _ = ensure_paths()

from ucm.integration.deepinfer.ucm_block_hasher import compute_prefix_chain  # noqa: E402
from ucm.integration.deepinfer.ucm_recovery import recover_store  # noqa: E402
from ucm.integration.deepinfer.ucm_store import (  # noqa: E402
    CRASH_POINTS as ALL_STORE_CRASH_POINTS,
    DIR_FSYNC_CRASH_POINTS as ALL_DIR_FSYNC_POINTS,
    PosixBlockStore,
    root_parent_chain_hash,
)

NON_DIR_FSYNC_CRASH_POINTS: tuple[str, ...] = tuple(sorted(ALL_STORE_CRASH_POINTS - ALL_DIR_FSYNC_POINTS))
DIR_FSYNC_CRASH_POINTS: tuple[str, ...] = tuple(sorted(ALL_DIR_FSYNC_POINTS))


def _build_chain(ns: str, num_blocks: int = 3) -> list[tuple[str, str]]:
    tokens = list(range(1, num_blocks * 128 + 1))
    return compute_prefix_chain(tokens, namespace=ns, tenant_id="tenant-probe", stride=128)


def _worker_concurrent_write(store_root: str, ns: str, worker_id: int) -> int:
    store = PosixBlockStore(root=store_root, checksum_algo="crc32c")
    chain = _build_chain(ns, num_blocks=3)
    parent_key = ""
    parent_chain = root_parent_chain_hash(ns)
    for idx, (key, phash) in enumerate(chain):
        kv_bytes = f"kv-block-{idx}-".encode("utf-8") + bytes([idx + 17]) * 1024
        res, entry, _ = store.put_block(
            namespace=ns,
            tenant_id="tenant-probe",
            key=key,
            block_index=idx,
            prefix_hash=phash,
            parent_key=parent_key,
            parent_chain_hash=parent_chain,
            kv_bytes=kv_bytes,
        )
        if res.status != "ok" or entry is None:
            print(f"worker {worker_id} put_block failed: {res}", file=sys.stderr)
            return 2
        parent_key = key
        parent_chain = entry["chain_hash"]
        if idx in (0, 2):
            state_bytes = f"state-boundary-{(idx + 1) * 128}-".encode("utf-8") + bytes([idx + 41]) * 256
            sres, _sentry, _ = store.put_snapshot(
                namespace=ns,
                tenant_id="tenant-probe",
                key=key,
                snapshot_boundary=(idx + 1) * 128,
                kv_chain_hash=entry["chain_hash"],
                state_bytes=state_bytes,
            )
            if sres.status != "ok":
                print(f"worker {worker_id} put_snapshot failed: {sres}", file=sys.stderr)
                return 3
    return 0


def _worker_crash_inject(store_root: str, ns: str, crash_point: str) -> int:
    # Step 1: Commit block 0 + snapshot@128 cleanly WITHOUT crash hook
    base_store = PosixBlockStore(root=store_root, checksum_algo="crc32c")
    chain = _build_chain(ns, num_blocks=2)
    k0, ph0 = chain[0]
    k1, ph1 = chain[1]
    res0, e0, _ = base_store.put_block(
        namespace=ns,
        tenant_id="tenant-probe",
        key=k0,
        block_index=0,
        prefix_hash=ph0,
        parent_key="",
        parent_chain_hash=root_parent_chain_hash(ns),
        kv_bytes=b"stable-kv-0" * 64,
    )
    assert res0.status == "ok" and e0 is not None
    base_store.put_snapshot(
        namespace=ns,
        tenant_id="tenant-probe",
        key=k0,
        snapshot_boundary=128,
        kv_chain_hash=e0["chain_hash"],
        state_bytes=b"stable-state-128" * 16,
    )

    # Step 2: Enable real os._exit(9) crash injection for block 1 + snapshot@256
    os.environ["UCM_CRASH_INJECT_POINT"] = crash_point
    crash_store = PosixBlockStore(root=store_root, checksum_algo="crc32c")
    res1, e1, _ = crash_store.put_block(
        namespace=ns,
        tenant_id="tenant-probe",
        key=k1,
        block_index=1,
        prefix_hash=ph1,
        parent_key=k0,
        parent_chain_hash=e0["chain_hash"],
        kv_bytes=b"new-kv-1" * 64,
    )
    assert res1.status == "ok" and e1 is not None
    crash_store.put_snapshot(
        namespace=ns,
        tenant_id="tenant-probe",
        key=k1,
        snapshot_boundary=256,
        kv_chain_hash=e1["chain_hash"],
        state_bytes=b"new-state-256" * 16,
    )
    return 0


def run_concurrent_write_probe(num_workers: int = 4) -> dict[str, Any]:
    """Spawn N OS processes writing identical blocks+snapshots concurrently."""
    ns = "ns-concurrent-probe-0001"
    with tempfile.TemporaryDirectory(prefix="ucm_probe_conc_") as tmpdir:
        procs: list[subprocess.Popen[str]] = []
        script = str(Path(__file__).resolve())
        for wid in range(num_workers):
            procs.append(
                subprocess.Popen(
                    [sys.executable, script, "--worker-concurrent", tmpdir, ns, str(wid)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        failures: list[str] = []
        for wid, p in enumerate(procs):
            out, err = p.communicate(timeout=30)
            if p.returncode != 0:
                failures.append(f"worker {wid} rc={p.returncode}: {err.strip() or out.strip()}")
        if failures:
            return {"status": "FAIL", "detail": "; ".join(failures)}

        store = PosixBlockStore(root=tmpdir, checksum_algo="crc32c")
        reports = {r.namespace: r for r in recover_store(store, orphan_tmp_ttl_s=0.0)}
        chain = _build_chain(ns, num_blocks=3)
        expected_parent = root_parent_chain_hash(ns)
        for idx, (key, _ph) in enumerate(chain):
            br = store.get_block(namespace=ns, key=key, bypass_l1=True, read_kv=True)
            expected_kv = f"kv-block-{idx}-".encode("utf-8") + bytes([idx + 17]) * 1024
            if not br.found or br.kv_corrupt or br.index_corrupt or br.index is None or br.kv_bytes != expected_kv:
                return {"status": "FAIL", "detail": f"block {idx} corrupted or mismatched: {br.detail}"}
            if br.index["parent_chain_hash"] != expected_parent:
                return {"status": "FAIL", "detail": f"block {idx} parent_chain_hash mismatch"}
            expected_parent = br.index["chain_hash"]
            if idx in (0, 2):
                sr = store.get_snapshot(
                    namespace=ns,
                    key=key,
                    expected_kv_chain_hash=br.index["chain_hash"],
                    bypass_l1=True,
                    read_state=True,
                )
                expected_st = f"state-boundary-{(idx + 1) * 128}-".encode("utf-8") + bytes([idx + 41]) * 256
                if not sr.found or sr.state_corrupt or sr.index_corrupt or sr.state_bytes != expected_st:
                    return {"status": "FAIL", "detail": f"snapshot {idx} corrupted or mismatched: {sr.detail}"}

        ns_dir = store.namespace_dir(ns)
        kv_files = [p for p in (ns_dir / "kv").rglob("*.bin") if p.is_file()]
        st_files = [p for p in (ns_dir / "state").rglob("*.bin") if p.is_file()]
        tmp_files = [p for p in (ns_dir / "tmp").iterdir() if p.is_file()]
        if len(kv_files) != 3 or len(st_files) != 2 or len(tmp_files) != 0:
            return {
                "status": "FAIL",
                "detail": f"unexpected file counts kv={len(kv_files)} state={len(st_files)} tmp={len(tmp_files)}",
            }
        return {
            "status": "PASS",
            "workers": num_workers,
            "valid_blocks": reports[ns].valid_blocks,
            "valid_snapshots": reports[ns].valid_snapshots,
        }


def run_crash_injection_probe() -> dict[str, Any]:
    """Run subprocess `os._exit(9)` crash injection at every write stage and verify recovery."""
    ns = "ns-crash-probe-0001"
    script = str(Path(__file__).resolve())
    chain = _build_chain(ns, num_blocks=2)
    k0, _ = chain[0]
    k1, _ = chain[1]

    point_results: dict[str, dict[str, Any]] = {}
    all_ok = True

    is_windows = platform.system().lower().startswith("win")
    active_points = NON_DIR_FSYNC_CRASH_POINTS if is_windows else tuple(sorted(ALL_STORE_CRASH_POINTS))
    executed_count = 0
    skipped_count = 0

    for cp in active_points:
        executed_count += 1
        with tempfile.TemporaryDirectory(prefix=f"ucm_probe_{cp}_") as tmpdir:
            proc = subprocess.run(
                [sys.executable, script, "--worker-crash", tmpdir, ns, cp],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode != 9:
                point_results[cp] = {
                    "status": "FAIL",
                    "detail": f"expected exit code 9, got {proc.returncode}: {proc.stderr.strip()}",
                }
                all_ok = False
                continue

            store = PosixBlockStore(root=tmpdir, checksum_algo="crc32c")
            reports = {r.namespace: r for r in recover_store(store, orphan_tmp_ttl_s=0.0)}
            rep = reports[ns]

            # Block 0 + snapshot@128 MUST ALWAYS survive unharmed
            b0 = store.get_block(namespace=ns, key=k0, bypass_l1=True, read_kv=True)
            if not (b0.found and not b0.kv_corrupt and not b0.index_corrupt and b0.index is not None and b0.kv_bytes == b"stable-kv-0" * 64):
                point_results[cp] = {"status": "FAIL", "detail": f"block 0 damaged: {b0.detail}"}
                all_ok = False
                continue
            s0 = store.get_snapshot(
                namespace=ns, key=k0, expected_kv_chain_hash=b0.index["chain_hash"], bypass_l1=True, read_state=True
            )
            if not (s0.found and not s0.state_corrupt and not s0.index_corrupt and s0.state_bytes == b"stable-state-128" * 16):
                point_results[cp] = {"status": "FAIL", "detail": f"snapshot 0 damaged: {s0.detail}"}
                all_ok = False
                continue

            # Block 1 & snapshot@256 must be EITHER absent OR completely valid (never partial/corrupt)
            b1 = store.get_block(namespace=ns, key=k1, bypass_l1=True, read_kv=True)
            if b1.kv_corrupt or b1.index_corrupt:
                point_results[cp] = {"status": "FAIL", "detail": f"block 1 corrupted after recovery: {b1.detail}"}
                all_ok = False
                continue
            if b1.found and (b1.kv_bytes != b"new-kv-1" * 64 or b1.index is None or b1.index["parent_chain_hash"] != b0.index["chain_hash"]):
                point_results[cp] = {"status": "FAIL", "detail": "block 1 payload/chain mismatch"}
                all_ok = False
                continue

            kv_only_points = {
                "after_index_link",
                "before_index_dir_fsync",
                "after_index_dir_fsync",
                "before_state_fsync",
                "after_state_fsync",
                "before_state_rename",
                "after_state_rename",
                "before_state_dir_fsync",
                "after_state_dir_fsync",
                "before_snapshot_fsync",
                "before_snapshot_link",
            }
            snap_committed_points = {"after_snapshot_link", "before_snapshot_dir_fsync", "after_snapshot_dir_fsync"}

            if b1.found and b1.index is not None:
                s1 = store.get_snapshot(
                    namespace=ns, key=k1, expected_kv_chain_hash=b1.index["chain_hash"], bypass_l1=True, read_state=True
                )
                if s1.state_corrupt or s1.index_corrupt:
                    point_results[cp] = {"status": "FAIL", "detail": f"snapshot 1 corrupted after recovery: {s1.detail}"}
                    all_ok = False
                    continue
                if s1.found and s1.state_bytes != b"new-state-256" * 16:
                    point_results[cp] = {"status": "FAIL", "detail": "snapshot 1 payload mismatch"}
                    all_ok = False
                    continue
                if cp in kv_only_points and s1.found:
                    point_results[cp] = {"status": "FAIL", "detail": f"snapshot 1 unexpectedly committed at {cp}"}
                    all_ok = False
                    continue
                if cp in snap_committed_points and not s1.found:
                    point_results[cp] = {"status": "FAIL", "detail": f"snapshot 1 missing after {cp}"}
                    all_ok = False
                    continue
            else:
                snap1_path = store.namespace_dir(ns) / "snapshots" / k1
                if snap1_path.exists():
                    point_results[cp] = {"status": "FAIL", "detail": "dangling snapshot 1 remained after recovery"}
                    all_ok = False
                    continue

            ns_dir = store.namespace_dir(ns)
            leftover_tmp = [
                p.name
                for sub in ("tmp", "index", "snapshots")
                if (ns_dir / sub).is_dir()
                for p in (ns_dir / sub).iterdir()
                if p.name.endswith(".tmp")
            ]
            if leftover_tmp:
                point_results[cp] = {"status": "FAIL", "detail": f"leftover tmp files: {leftover_tmp}"}
                all_ok = False
                continue

            point_results[cp] = {
                "status": "PASS",
                "block1_present": b1.found,
                "valid_blocks": rep.valid_blocks,
                "valid_snapshots": rep.valid_snapshots,
                "removed_tmp": rep.removed_tmp_files,
                "removed_unreferenced": rep.removed_unreferenced_blobs,
            }

    if is_windows:
        for cp in DIR_FSYNC_CRASH_POINTS:
            skipped_count += 1
            point_results[cp] = {
                "status": "SKIP",
                "allowed_skip_ref": "platform:windows-no-dir-fsync",
                "detail": "Windows does not support POSIX directory fd fsync",
            }

    return {
        "status": "PASS" if all_ok else "FAIL",
        "executed_points": executed_count,
        "skipped_points": skipped_count,
        "total_points": len(ALL_STORE_CRASH_POINTS),
        "points": point_results,
    }


def run_all_probes() -> dict[str, Any]:
    conc = run_concurrent_write_probe()
    crash = run_crash_injection_probe()
    ok = conc["status"] == "PASS" and crash["status"] == "PASS"
    return {
        "ok": ok,
        "concurrent_write": conc,
        "crash_injection": crash,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PosixBlockStore multiprocess & crash-injection probe.")
    parser.add_argument("--worker-concurrent", nargs=3, metavar=("ROOT", "NS", "WID"))
    parser.add_argument("--worker-crash", nargs=3, metavar=("ROOT", "NS", "POINT"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.worker_concurrent:
        root, ns, wid = args.worker_concurrent
        return _worker_concurrent_write(root, ns, int(wid))
    if args.worker_crash:
        root, ns, point = args.worker_crash
        return _worker_crash_inject(root, ns, point)

    res = run_all_probes()
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"concurrent_write: [{res['concurrent_write']['status']}] {res['concurrent_write']}")
        print(f"crash_injection:  [{res['crash_injection']['status']}]")
        for cp, info in res["crash_injection"]["points"].items():
            extra = info.get("allowed_skip_ref") or f"block1={info.get('block1_present')} valid_blocks={info.get('valid_blocks')}"
            print(f"  [{info['status']}] {cp}: {extra}")
        print(f"OVERALL: {'PASS' if res['ok'] else 'FAIL'}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
