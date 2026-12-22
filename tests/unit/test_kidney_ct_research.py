from __future__ import annotations

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

import medical.kidney_ct_research as kidney_ct


class _FakeModel:
    def predict(self, batch, verbose=0):
        self.batch = batch
        return np.asarray([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32)


class KidneyCTResearchTests(unittest.TestCase):
    def test_preprocessing_matches_rgb_380_square_model_contract(self):
        image = Image.new("RGB", (40, 20), color=(200, 100, 50))

        batch = kidney_ct.preprocess_ct_slice(image)

        self.assertEqual(batch.shape, (1, 380, 380, 3))
        self.assertEqual(batch.dtype, np.float32)
        np.testing.assert_allclose(batch[0, 100, 100], [200.0, 100.0, 50.0], atol=1.0)

    def test_rejects_checkpoint_hash_mismatch_before_deserialization(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "candidate.keras"
            path.write_bytes(b"not the pinned checkpoint")
            expected = hashlib.sha256(b"different file").hexdigest()
            with patch.object(kidney_ct, "_keras_torch_backend") as keras_loader:
                with self.assertRaisesRegex(ValueError, "SHA-256 checkpoint không khớp"):
                    kidney_ct.load_kidney_ct_research_model(path, expected_sha256=expected)
            keras_loader.assert_not_called()

    def test_prediction_returns_upstream_class_order_and_research_flags(self):
        image = Image.new("RGB", (20, 20), color=(100, 100, 100))
        model = _FakeModel()

        result = kidney_ct.predict_kidney_ct_slice(image, model=model)

        self.assertEqual(result.predicted_class, "Tumor")
        self.assertAlmostEqual(result.score, 0.4)
        self.assertEqual(tuple(result.scores), kidney_ct.CLASS_LABELS)
        self.assertTrue(result.research_only)
        self.assertFalse(result.clinical_validation)
        self.assertEqual(model.batch.shape, (1, 380, 380, 3))

    def test_prediction_rejects_invalid_probability_vector(self):
        class InvalidModel:
            def predict(self, batch, verbose=0):
                return np.asarray([[0.1, 0.2, 0.3, 0.2]])

        with self.assertRaisesRegex(ValueError, "không phải vector softmax"):
            kidney_ct.predict_kidney_ct_slice(Image.new("RGB", (10, 10)), model=InvalidModel())


if __name__ == "__main__":
    unittest.main()