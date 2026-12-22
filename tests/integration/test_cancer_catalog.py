from __future__ import annotations

import unittest
from pathlib import Path

from medical.cancer_catalog import (
    COMMON_CANCER_TARGETS,
    get_cancer_target,
    supported_cancer_labels,
    supported_cancer_modalities,
)
from medical.cancer_model_registry import modality_key, target_model_paths


class CancerCatalogTests(unittest.TestCase):
    def test_catalog_has_eleven_supported_targets(self) -> None:
        targets = list(COMMON_CANCER_TARGETS)
        self.assertEqual(len(targets), 11)
        keys = {t.key for t in targets}
        self.assertIn("brain", keys)
        self.assertNotIn("spleen", keys)
        self.assertTrue(all(not hasattr(target, "model_ready") for target in targets))

    def test_supported_cancer_labels_lists_all_targets(self) -> None:
        labels = supported_cancer_labels()
        self.assertEqual(len(labels), 11)
        self.assertIn("Ung thư não", labels)
        self.assertIn("Ung thư tuyến giáp", labels)
        self.assertNotIn("Ung thư lách", labels)

    def test_catalog_includes_brain_modalities(self) -> None:
        modalities = supported_cancer_modalities()
        for expected in ("MRI não", "CT sọ não", "PET/CT não"):
            self.assertIn(expected, modalities)

    def test_lookup_returns_known_targets(self) -> None:
        self.assertEqual(get_cancer_target("BRAIN").key, "brain")
        self.assertEqual(get_cancer_target("thyroid").key, "thyroid")
        self.assertIsNone(get_cancer_target("unknown"))

    def test_xray_modality_resolves_to_runtime_slot(self) -> None:
        base = Path("models/pretrained/cancers")
        self.assertEqual(modality_key("X-quang ngực"), "xray")
        paths = target_model_paths("lung", base, "X-quang ngực")
        self.assertEqual(paths["directory"], base / "lung" / "xray")


if __name__ == "__main__":
    unittest.main()
