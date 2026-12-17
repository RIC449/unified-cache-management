"""Test fixtures & helpers for UCM DeepInfer Phase 1 local validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ucm.integration.deepinfer.ucm_block_hasher import generate_weights_manifest
from ucm.integration.deepinfer.ucm_config import UcmDeepInferConfig, validate_ucm_config


def create_mock_model_dir(
    model_dir: Path,
    *,
    with_manifest: bool = True,
    weight_bytes: bytes = b"mock-safetensors-weights-v1",
    window_size: int = 128,
    extra_optional: bool = False,
) -> dict[str, Any]:
    """Create a minimal valid FR-02.1 model directory with core required files."""
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v4_flash", "window_size": [window_size, -1]}),
        encoding="utf-8",
    )
    (model_dir / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8")
    (model_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": {}}), encoding="utf-8")
    (model_dir / "model-00001.safetensors").write_bytes(weight_bytes)
    if extra_optional:
        (model_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": 2}), encoding="utf-8")
    manifest_info: dict[str, Any] = {}
    if with_manifest:
        manifest_info = generate_weights_manifest(model_dir)
    return {"model_dir": str(model_dir), **manifest_info}


@dataclass
class SimpleCacheConfig:
    block_size: int = 128
    num_gpu_blocks: int = 512
    bytes_per_block: int = 1024
    bytes_of_state_per_seqs: int = 256
    cp_size: int = 1
    dtype: str = "bfloat16"
    window_size: int = 128
    max_backtracking_tokens: int = 0
    use_nextn_decode: int = 5
    max_nextn: int = 5
    engine_version: str = "cdd32f0"


def make_local_mock_config(
    store_root: str | Path,
    *,
    model_root: Optional[str | Path] = None,
    **overrides: Any,
) -> UcmDeepInferConfig:
    raw: dict[str, Any] = {
        "profile": "local-mock",
        "root": str(store_root),
        "allow_plaintext": True,
        "tenant_isolation": True,
        "block_checksum_algo": "crc32c",
        "enable_record_traces": True,
    }
    if model_root is not None:
        raw["model_root"] = str(model_root)
    raw.update(overrides)
    return validate_ucm_config(raw, runtime_check=False)
