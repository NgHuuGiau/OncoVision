from __future__ import annotations

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image

import medical.lung_ct_research as lung_ct


class _FakeModel:
    def __call__(self, batch):
        self.batch = batch
        return torch.tensor([[0.1, 0.2, 0.3, 0.4]])


class LungCTResearchTests(unittest.TestCase):
    def test_preprocessing_matches_rgb_224_imagenet_contract(self):
        batch = lung_ct.preprocess_lung_ct_slice(Image.new("RGB", (40, 20), color=(255, 0, 0)))

        self.assertEqual(tuple(batch.shape), (1, 3, 224, 224))
        self.assertEqual(batch.dtype, torch.float32)
        torch.testing.assert_close(
            batch[0, :, 100, 100],
            torch.tensor([(1.0 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225]),
        )

    def test_hash_mismatch_is_rejected_before_model_build(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "candidate.pt"
            path.write_bytes(b"not the pinned checkpoint")
            expected = hashlib.sha256(b"a different checkpoint").hexdigest()
            with patch.object(lung_ct, "_build_model") as build_model:
                with self.assertRaisesRegex(ValueError, "SHA-256 checkpoint phổi/CT không khớp"):
                    lung_ct.load_lung_ct_research_model(path, expected_sha256=expected)
            build_model.assert_not_called()

    def test_prediction_returns_pinned_labels_and_research_flags(self):
        model = _FakeModel()

        result = lung_ct.predict_lung_ct_slice(Image.new("RGB", (20, 20)), model=model)

        self.assertEqual(result.predicted_class, "squamous.cell.carcinoma")
        expected_score = torch.softmax(torch.tensor([[0.1, 0.2, 0.3, 0.4]]), dim=1)[0, 3].item()
        self.assertAlmostEqual(result.score, expected_score)
        self.assertEqual(tuple(result.scores), lung_ct.CLASS_LABELS)
        self.assertTrue(result.research_only)
        self.assertFalse(result.clinical_validation)
        self.assertEqual(tuple(model.batch.shape), (1, 3, 224, 224))

    def test_prediction_rejects_wrong_output_shape(self):
        class InvalidModel:
            def __call__(self, batch):
                return torch.zeros((1, 3))

        with self.assertRaisesRegex(ValueError, r"cần \(1, 4\)"):
            lung_ct.predict_lung_ct_slice(Image.new("RGB", (10, 10)), model=InvalidModel())


if __name__ == "__main__":
    unittest.main()