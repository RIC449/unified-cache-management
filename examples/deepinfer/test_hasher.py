"""Namespace, weights manifest, B.4 known vectors, prefix chain, and YoCo tests (U-P1-02 & U-P1-03)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from _bootstrap import ensure_paths

ensure_paths()

from ucm.integration.deepinfer.spi import (  # noqa: E402
    ERR_INVALID_CONFIG,
    ERR_LAYOUT_MISMATCH,
    ERR_WEIGHTS_MANIFEST_MISMATCH,
    SpiError,
)
from ucm.integration.deepinfer.testing import create_mock_model_dir  # noqa: E402
from ucm.integration.deepinfer.ucm_block_hasher import (  # noqa: E402
    MANIFEST_FILENAME,
    compute_decode_persist_boundary,
    compute_namespace,
    compute_prefix_chain,
    compute_prefix_root,
    compute_weights_digest_from_hashes,
    derive_keep_tokens,
    generate_weights_manifest,
    plan_snapshots,
    verify_and_compute_weights_digest,
)

# Normative Appendix B.4 known-answer vectors
KNOWN_VECTOR_WEIGHTS_DIGEST = "375de155436271d3f9764154664297643b34c88d25aa79c54b49ad0df06af82a"
KNOWN_VECTOR_NAMESPACE = "ns-4ce0e384b916a107712ce9052ea98749"
KNOWN_VECTOR_ROOT = "3ed6fd06c84f7a88c36ea13748c49133eb01411dedca14d7b609a5214508ed64"
KNOWN_VECTOR_KEY0 = "k-16929b13f2cbb2ada1deaf1327a2aded"
KNOWN_VECTOR_KEY1 = "k-cbc558ea69001ace892f3c56104aa568"


def test_appendix_b4_known_answer_vectors() -> None:
    wd = compute_weights_digest_from_hashes(
        {
            "config.json": hashlib.sha256(b"{}").hexdigest(),
            "model-00001.safetensors": hashlib.sha256(b"abc").hexdigest(),
        }
    )
    assert wd == KNOWN_VECTOR_WEIGHTS_DIGEST

    ns = compute_namespace(
        tenant_id="tenant-a",
        weights_digest=wd,
        model_id="test-model",
        revision="r1",
        dtype="bfloat16",
        block_size=128,
        stride=128,
        cp_size=1,
        mtp=False,
        mtp_varlen=False,
        zos=False,
        yoco="off",
        keep_tokens=0,
        protocol_version="1.0",
        kv_format_version="UCM-DI-KV-v1",
        engine_version="cdd32f0",
    )
    assert ns == KNOWN_VECTOR_NAMESPACE

    root = compute_prefix_root(ns, "tenant-a", "")
    assert root.hex() == KNOWN_VECTOR_ROOT

    chain = compute_prefix_chain(
        list(range(1, 257)), namespace=ns, tenant_id="tenant-a", media_digest="", stride=128
    )
    assert len(chain) == 2
    assert chain[0][0] == KNOWN_VECTOR_KEY0
    assert chain[1][0] == KNOWN_VECTOR_KEY1


def test_weights_manifest_scan_verify_and_tamper(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    # Without manifest first
    create_mock_model_dir(model_dir, with_manifest=False, extra_optional=True)
    wd_no_manifest, _ = verify_and_compute_weights_digest(model_dir, manifest_path=None)

    # Generate manifest -> digest MUST be identical to no-manifest scan
    manifest = generate_weights_manifest(model_dir)
    manifest_path = model_dir / MANIFEST_FILENAME
    assert manifest["weights_digest"] == wd_no_manifest
    wd_with_manifest, _ = verify_and_compute_weights_digest(model_dir, manifest_path=manifest_path)
    assert wd_with_manifest == wd_no_manifest

    # Same-size byte tamper MUST fail full sha256 verification
    wpath = model_dir / "model-00001.safetensors"
    orig = wpath.read_bytes()
    tampered = bytes([orig[0] ^ 0xFF]) + orig[1:]
    assert len(tampered) == len(orig)
    wpath.write_bytes(tampered)
    with pytest.raises(SpiError) as ei:
        verify_and_compute_weights_digest(model_dir, manifest_path=manifest_path)
    assert ei.value.code == ERR_WEIGHTS_MANIFEST_MISMATCH

    # Restore and test extra weight file not in manifest
    wpath.write_bytes(orig)
    (model_dir / "model-00002.safetensors").write_bytes(b"extra")
    with pytest.raises(SpiError) as ei:
        verify_and_compute_weights_digest(model_dir, manifest_path=manifest_path)
    assert ei.value.code == ERR_WEIGHTS_MANIFEST_MISMATCH
    (model_dir / "model-00002.safetensors").unlink()

    # Missing file listed in manifest
    (model_dir / "generation_config.json").unlink()
    with pytest.raises(SpiError) as ei:
        verify_and_compute_weights_digest(model_dir, manifest_path=manifest_path)
    assert ei.value.code == ERR_WEIGHTS_MANIFEST_MISMATCH

    # Missing manifest file itself when manifest_path is given
    manifest_path.unlink()
    with pytest.raises(SpiError) as ei:
        verify_and_compute_weights_digest(model_dir, manifest_path=manifest_path)
    assert ei.value.code == ERR_WEIGHTS_MANIFEST_MISMATCH


def test_weights_core_required_files_enforced(tmp_path: Path) -> None:
    empty_dir = tmp_path / "incomplete"
    empty_dir.mkdir()
    (empty_dir / "config.json").write_text("{}", encoding="utf-8")
    # Missing tokenizer & safetensors
    with pytest.raises(SpiError) as ei:
        verify_and_compute_weights_digest(empty_dir, manifest_path=None, require_core=True)
    assert ei.value.code == ERR_WEIGHTS_MANIFEST_MISMATCH


def test_namespace_sensitivity_and_layout_guard() -> None:
    base = dict(
        tenant_id="tenant-a",
        weights_digest="0" * 64,
        model_id="m1",
        revision="r1",
        dtype="bfloat16",
        block_size=128,
        stride=128,
        cp_size=1,
        mtp=False,
        mtp_varlen=False,
        zos=False,
        yoco="off",
        keep_tokens=0,
        kv_format_version="UCM-DI-KV-v1",
        engine_version="cdd32f0",
    )
    ns0 = compute_namespace(**base)
    assert compute_namespace(**{**base, "tenant_id": "tenant-b"}) != ns0
    assert compute_namespace(**{**base, "kv_format_version": "UCM-DI-KV-v2"}) != ns0
    assert compute_namespace(**{**base, "engine_version": "deadbeef"}) != ns0
    assert compute_namespace(**{**base, "mtp": True}) != ns0
    assert compute_namespace(**{**base, "yoco": "mask", "keep_tokens": 140}) != ns0

    # Block size != 128 rejected
    with pytest.raises(SpiError) as ei:
        compute_namespace(**{**base, "block_size": 64})
    assert ei.value.code == ERR_LAYOUT_MISMATCH

    # Media digest changes prefix chain
    c1 = compute_prefix_chain(list(range(128)), namespace=ns0, tenant_id="tenant-a", media_digest="")
    c2 = compute_prefix_chain(list(range(128)), namespace=ns0, tenant_id="tenant-a", media_digest="img-sha256-abc")
    assert c1[0][0] != c2[0][0]

    # Length < stride produces zero keys
    assert compute_prefix_chain(list(range(127)), namespace=ns0, tenant_id="tenant-a") == []


def test_yoco_4_state_derive_keep_tokens() -> None:
    # 1. yoco off -> 0
    assert derive_keep_tokens("off", window_size=128, max_backtracking_tokens=16) == 0

    # 2. implicit (None) -> window_size + max_backtracking_tokens
    assert derive_keep_tokens("mask", window_size=128, max_backtracking_tokens=0) == 128
    assert derive_keep_tokens("mask", window_size=128, max_backtracking_tokens=16) == 144

    # 3. keep_tokens_conservative=True -> window_size + runtime_bt (128 + 16 = 144 for max_nextn=5)
    assert (
        derive_keep_tokens("mask", window_size=128, max_backtracking_tokens=0, keep_tokens_conservative=True) == 144
    )

    # 4a. explicit >= required passes (e.g. 140 when window_size=128, max_backtracking=0)
    assert (
        derive_keep_tokens("mask", window_size=128, max_backtracking_tokens=0, explicit_keep_tokens=140) == 140
    )

    # 4b. explicit < required -> Fail-Closed ERR_INVALID_CONFIG
    with pytest.raises(SpiError) as ei:
        derive_keep_tokens("mask", window_size=128, max_backtracking_tokens=16, explicit_keep_tokens=140)
    assert ei.value.code == ERR_INVALID_CONFIG


def test_plan_snapshots_and_decode_boundary() -> None:
    # L=40000, keep=0, interval=32768, stride=128 -> kv_cap=floor(40000/128)*128=39936 -> [32768, 39936]
    assert plan_snapshots(40000, keep_tokens=0, stride=128, snapshot_interval_tokens=32768) == [32768, 39936]

    # L=40000, keep=140 -> kv_cap=floor((40000-140)/128)*128=39808 -> [32768, 39808]
    assert plan_snapshots(40000, keep_tokens=140, stride=128, snapshot_interval_tokens=32768) == [32768, 39808]

    # Union with chunk_checkpoints, aligned/deduped/sorted (300 unaligned ignored)
    pts = plan_snapshots(
        512,
        keep_tokens=0,
        stride=128,
        snapshot_interval_tokens=32768,
        chunk_checkpoints=[128, 256, 300, 512, 256],
    )
    assert pts == [128, 256, 512]

    # L <= keep_tokens or L < stride -> []
    assert plan_snapshots(128, keep_tokens=140, stride=128) == []
    assert plan_snapshots(100, keep_tokens=0, stride=128) == []

    # Decode persist boundary
    assert compute_decode_persist_boundary(256, keep_tokens=0, stride=128) == 256
    assert compute_decode_persist_boundary(256, keep_tokens=140, stride=128) == 0  # 256-140=116 < 128
    assert compute_decode_persist_boundary(270, keep_tokens=140, stride=128) == 128  # 270-140=130 -> 128
    assert compute_decode_persist_boundary(127, keep_tokens=0, stride=128) == 0
