from __future__ import annotations

import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from medical.classifier import (
    UltralyticsClassifierModel,
    _checkpoint_global_names,
    load_medical_classifier,
)


class _FakeProbs:
    data = torch.tensor([0.1, 0.7, 0.2])


class _FakeResult:
    probs = _FakeProbs()


class _FakeBackend:
    def __init__(self) -> None:
        self.names = {0: "a", 1: "b", 2: "c"}
        self.model = torch.nn.Linear(2, 2)

    def predict(self, source, verbose=False):
        return [_FakeResult()]


class ClassifierTests(unittest.TestCase):
    def test_ultralytics_adapter_predict(self) -> None:
        wrapper = UltralyticsClassifierModel.from_backend(_FakeBackend())
        self.assertEqual(wrapper.class_labels, ("a", "b", "c"))
        predictions = wrapper.predict("x", top_k=2)
        self.assertEqual([p.label for p in predictions], ["b", "c"])
        self.assertAlmostEqual(predictions[0].confidence, 0.7, places=5)

    def test_checkpoint_global_names_reads_ultralytics_marker(self) -> None:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "yolo.pt"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(
                    "archive/data.pkl",
                    b"\x80\x02cultralytics.nn.tasks\nClassificationModel\n.",
                )
            self.assertIn("ultralytics.nn.tasks.ClassificationModel", _checkpoint_global_names(path))

    def test_load_medical_classifier_reports_wrong_contract(self) -> None:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "raw.pt"
            torch.save({"features.0.weight": torch.zeros(4, 3, 3, 3)}, path)
            with self.assertRaisesRegex(TypeError, "không phải classifier hợp lệ"):
                load_medical_classifier(path)


if __name__ == "__main__":
    unittest.main()
