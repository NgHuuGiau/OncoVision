"""Create a static inventory of local model artifacts without loading them."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "models" / "pretrained"
MODEL_SUFFIXES = frozenset({".bin", ".ckpt", ".keras", ".onnx", ".pt", ".pt2", ".pth", ".safetensors", ".ts"})
CHUNK_SIZE = 1024 * 1024


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_local_models(root: Path = DEFAULT_MODEL_ROOT) -> dict[str, Any]:
    """Return paths, sizes, and hashes; never import or deserialize a checkpoint."""
    root = Path(root)
    if root.is_symlink():
        raise ValueError(f"Model inventory root must not be a symlink: {root}")
    try:
        resolved_root = root.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Model inventory root is not accessible: {root}") from exc
    if not resolved_root.is_dir():
        raise ValueError(f"Model inventory root is not a directory: {resolved_root}")

    artifacts: list[dict[str, Any]] = []
    for path in sorted(resolved_root.rglob("*")):
        if path.is_symlink() or not path.is_file() or path.suffix.casefold() not in MODEL_SUFFIXES:
            continue
        try:
            resolved_path = path.resolve(strict=True)
            relative_path = resolved_path.relative_to(resolved_root)
            before = resolved_path.stat()
            sha256 = _sha256_file(resolved_path)
            after = resolved_path.stat()
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Unable to safely inventory model artifact {path}") from exc
        if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise RuntimeError(f"Model artifact changed while being hashed: {path}")
        artifacts.append(
            {
                "path": relative_path.as_posix(),
                "size_bytes": before.st_size,
                "sha256": sha256,
            }
        )

    return {
        "root": str(resolved_root),
        "hash_algorithm": "sha256",
        "artifact_count": len(artifacts),
        "total_bytes": sum(a["size_bytes"] for a in artifacts),
        "artifacts": artifacts,
    }


def summarize_inventory(inventory: dict[str, Any]) -> dict[str, Any]:
    """Return artifact counts grouped by file format."""
    formats: dict[str, int] = {}
    for artifact in inventory.get("artifacts", []):
        suffix = Path(artifact["path"]).suffix.lower() or "(no ext)"
        formats[suffix] = formats.get(suffix, 0) + 1
    return {
        "artifact_count": inventory.get("artifact_count", 0),
        "formats": formats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inventory local model artifacts.")
    parser.add_argument("root", nargs="?", default=str(DEFAULT_MODEL_ROOT))
    args = parser.parse_args()
    inventory = inventory_local_models(Path(args.root))
    print(json.dumps(summarize_inventory(inventory), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
