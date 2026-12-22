from __future__ import annotations

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.audit_local_models import inventory_local_models, summarize_inventory


class ModelArtifactInventoryTests(unittest.TestCase):
    def test_inventory_hashes_model_artifacts_without_loading_them(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            weights = root / "nested" / "classifier.PT"
            weights.parent.mkdir()
            payload = b"not-a-real-checkpoint"
            weights.write_bytes(payload)
            (root / "README.md").write_text("metadata", encoding="utf-8")
            (root / "metadata.json").write_text("{}", encoding="utf-8")

            inventory = inventory_local_models(root)

            self.assertEqual(inventory["artifact_count"], 1)
            self.assertEqual(inventory["total_bytes"], len(payload))
            self.assertEqual(
                inventory["artifacts"],
                [
                    {
                        "path": "nested/classifier.PT",
                        "size_bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ],
            )

    def test_summary_reports_artifact_counts_by_format(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "first.pt").write_bytes(b"first")
            (root / "second.PTH").write_bytes(b"second")

            summary = summarize_inventory(inventory_local_models(root))

            self.assertEqual(summary["artifact_count"], 2)
            self.assertEqual(summary["formats"], {".pth": 1, ".pt": 1})

    def test_inventory_rejects_missing_root(self) -> None:
        with TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing"
            with self.assertRaisesRegex(ValueError, "not accessible"):
                inventory_local_models(missing)


if __name__ == "__main__":
    unittest.main()