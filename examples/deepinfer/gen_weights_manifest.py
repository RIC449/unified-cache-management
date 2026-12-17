"""Generate `weights_manifest.json` for a model directory (FR-02.1 / U-P1-03)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import ensure_paths

ensure_paths()

from ucm.integration.deepinfer.ucm_block_hasher import generate_weights_manifest  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate weights_manifest.json for DeepInfer x UCM.")
    parser.add_argument("model_dir", type=str, help="Path to model directory containing config.json & weights.")
    parser.add_argument("--output", type=str, default=None, help="Optional explicit manifest output path.")
    args = parser.parse_args(argv)

    out_path = Path(args.output) if args.output else None
    manifest = generate_weights_manifest(Path(args.model_dir), output_path=out_path)
    print(
        json.dumps(
            {
                "status": "OK",
                "model_dir": str(Path(args.model_dir).resolve()),
                "manifest_path": manifest["manifest_path"],
                "weights_digest": manifest["weights_digest"],
                "file_count": len(manifest["files"]),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
