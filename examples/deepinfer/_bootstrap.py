"""Shared path bootstrap for DeepInfer x UCM Phase 1 local validation & tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def repo_roots() -> tuple[Path, Path]:
    """Return `(ucm_root, deepinfer_root)`."""
    ucm_root = Path(__file__).resolve().parents[2]
    env_deep = os.environ.get("DEEPINFER_REPO_ROOT")
    if env_deep:
        deep_root = Path(env_deep).resolve()
    else:
        deep_root = (ucm_root.parent / "DeepInfer").resolve()
    return ucm_root, deep_root


def ensure_paths() -> tuple[Path, Path]:
    """Insert both UCM and DeepInfer repo roots into `sys.path` if missing."""
    ucm_root, deep_root = repo_roots()
    for p in (deep_root, ucm_root):
        s = str(p)
        if p.is_dir() and s not in sys.path:
            sys.path.insert(0, s)
    return ucm_root, deep_root
