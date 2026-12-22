import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

import medical.cancer_model_registry as registry
from medical.cancer_model_registry import (
    find_cancer_model,
    list_cancer_models,
    target_model_paths,
)


def _write_project_classifier(path: Path, num_classes: int = 2) -> None:
    from medical.cnn_classifier import MedicalCNNClassifier

    model = MedicalCNNClassifier(num_classes=num_classes, backbone="resnet18", pretrained=False)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_labels": ["a", "b"][:num_classes],
            "num_classes": num_classes,
            "backbone": "resnet18",
            "image_size": 32,
        },
        path,
    )


class CancerRegistryTests(unittest.TestCase):
    def test_demo_mode_blocked_in_production(self):
        self.assertTrue(registry._demo_conflicts_with_production(True, "production"))
        self.assertTrue(registry._demo_conflicts_with_production(True, " PROD "))
        self.assertFalse(registry._demo_conflicts_with_production(True, "development"))
        self.assertFalse(registry._demo_conflicts_with_production(False, "production"))

    def setUp(self):
        registry._PROBE_CACHE.clear()
        registry._FILE_SHA_CACHE.clear()
        self.catalog_gate_patcher = patch.object(
            registry, "catalogued_model_entry", return_value={"labels": None}
        )
        self.catalog_gate_patcher.start()
        self.addCleanup(self.catalog_gate_patcher.stop)

    def tearDown(self):
        registry._PROBE_CACHE.clear()
        registry._FILE_SHA_CACHE.clear()

    def test_private_catalog_path_can_be_configured_without_changing_tracked_catalog(self):
        with patch.dict("os.environ", {"ONCOVISION_MODEL_CATALOG": "models/model_catalog.local.json"}, clear=False):
            self.assertEqual(registry.get_model_catalog_path(), registry.PROJECT_ROOT / "models/model_catalog.local.json")

        with patch.dict("os.environ", {"ONCOVISION_MODEL_CATALOG": ""}, clear=False):
            self.assertEqual(registry.get_model_catalog_path(), registry.PROJECT_ROOT / "models/model_catalog.json")

    def test_catalog_gate_checks_metadata_slot_and_checkpoint_hash(self):
        self.catalog_gate_patcher.stop()
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "cancers" / "brain" / "mri" / "classifier.pt"
            checkpoint.parent.mkdir(parents=True)
            payload = b"verified-model"
            checkpoint.write_bytes(payload)
            entry = {
                "target": "brain",
                "kind": "classifier",
                "modality": "mri",
                "repo": "owner/model",
                "file": "weights.pt",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "license": "CC BY-NC 4.0",
                "license_evidence": "https://example.org/model-card",
                "labels": ["normal", "tumor"],
                "evaluation": {
                    "dataset": "external-test-v1",
                    "modality": "mri",
                    "patient_split": True,
                    "metrics": {"sensitivity": 0.8},
                    "report_sha256": "1" * 64,
                    "report_url": "https://example.org/evaluation-report",
                },
            }
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({"entries": [entry]}), encoding="utf-8")
            self.assertTrue(
                registry.is_catalogued_model(
                    checkpoint, "brain", "classifier", "MRI não", base=root / "cancers", catalog_path=catalog
                )
            )
            self.assertFalse(
                registry.is_catalogued_model(
                    checkpoint, "brain", "classifier", "ct", base=root / "cancers", catalog_path=catalog
                )
            )
            checkpoint.write_bytes(b"modified-checkpoint")
            self.assertFalse(
                registry.is_catalogued_model(
                    checkpoint, "brain", "classifier", "mri", base=root / "cancers", catalog_path=catalog
                )
            )

    def test_unqualified_artifact_is_not_deserialized(self):
        with TemporaryDirectory() as temp_dir:
            brain_dir = Path(temp_dir) / "brain"
            brain_dir.mkdir()
            (brain_dir / "detector.pt").write_bytes(b"untrusted")
            with patch.object(registry, "catalogued_model_entry", return_value=None), patch.object(
                registry, "probe_runtime_capability"
            ) as probe:
                status = find_cancer_model("brain", base=Path(temp_dir))
            self.assertTrue(status["artifact_ready"])
            self.assertFalse(status["runtime_ready"])
            self.assertIn("chưa được nạp", status["note"])
            probe.assert_not_called()

    def test_classifier_runtime_probe_requires_exact_catalog_labels(self):
        with TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "classifier.pt"
            checkpoint.write_bytes(b"mock-checkpoint")
            wrapper = SimpleNamespace(class_labels=("normal", "tumor"))
            with patch("medical.cnn_classifier.is_cnn_classifier_path", return_value=True), patch(
                "medical.cnn_classifier.load_cnn_classifier", return_value=wrapper
            ):
                mismatch, reason = registry.probe_runtime_capability(
                    checkpoint, "classifier", expected_labels=("normal", "malignant")
                )
                matched, _ = registry.probe_runtime_capability(
                    checkpoint, "classifier", expected_labels=("normal", "tumor")
                )
            self.assertFalse(mismatch)
            self.assertIn("nhãn classifier không khớp", reason)
            self.assertTrue(matched)

    def test_lists_all_cancer_groups(self):
        with TemporaryDirectory() as temp_dir:
            models = list_cancer_models(base=Path(temp_dir))
        self.assertEqual(len(models), 11)
        self.assertEqual({model["key"] for model in models}, {
            "liver", "lung", "breast", "stomach", "colorectal", "prostate",
            "cervical", "kidney", "pancreas", "thyroid", "brain",
        })

    def test_brain_artifact_detected_when_present(self):
        with TemporaryDirectory() as temp_dir:
            brain_dir = Path(temp_dir) / "brain"
            brain_dir.mkdir()
            _write_project_classifier(brain_dir / "brain_classifier.pt")
            m = find_cancer_model("brain", base=Path(temp_dir))
        self.assertTrue(m["artifact_ready"])
        self.assertTrue(m["runtime_ready"])
        self.assertTrue(m["classification_ready"])
        self.assertEqual(m["kind"], "torch-state")

    def test_classifier_missing_num_classes_is_not_runtime_ready(self):
        # Checkpoint chỉ có 2 key như tài liệu cũ: status từng báo sẵn sàng
        # nhưng analyze crash KeyError 'num_classes'. Probe phải chạy load thật.
        with TemporaryDirectory() as temp_dir:
            brain_dir = Path(temp_dir) / "brain"
            brain_dir.mkdir()
            torch.save({"model_state_dict": {}, "class_labels": ["a", "b"]}, brain_dir / "classifier.pt")
            m = find_cancer_model("brain", base=Path(temp_dir))
        self.assertFalse(m["classification_ready"])
        self.assertFalse(m["runtime_ready"])
        self.assertIn("num_classes", m["note"])

    def test_garbage_classifier_is_not_runtime_ready(self):
        with TemporaryDirectory() as temp_dir:
            brain_dir = Path(temp_dir) / "brain"
            brain_dir.mkdir()
            (brain_dir / "classifier.pt").write_bytes(b"weights")
            m = find_cancer_model("brain", base=Path(temp_dir))
        self.assertTrue(m["artifact_ready"])
        self.assertFalse(m["classification_ready"])
        self.assertFalse(m["runtime_ready"])
        self.assertIn("không chạy được runtime", m["note"])

    def test_detector_task_is_checked_with_ultralytics(self):
        with TemporaryDirectory() as temp_dir:
            brain_dir = Path(temp_dir) / "brain"
            brain_dir.mkdir()
            detector = brain_dir / "detector.pt"
            detector.write_bytes(b"weights")

            with patch("ultralytics.YOLO") as yolo:
                yolo.return_value.task = "classify"
                m = find_cancer_model("brain", base=Path(temp_dir))
            self.assertFalse(m["localization_ready"])
            self.assertIn("task=", m["note"])

            registry._PROBE_CACHE.clear()
            with patch("ultralytics.YOLO") as yolo:
                yolo.return_value.task = "detect"
                m = find_cancer_model("brain", base=Path(temp_dir))
            self.assertTrue(m["localization_ready"])
            self.assertTrue(m["runtime_ready"])

    def test_garbage_detector_is_not_runtime_ready(self):
        with TemporaryDirectory() as temp_dir:
            brain_dir = Path(temp_dir) / "brain"
            brain_dir.mkdir()
            (brain_dir / "detector.pt").write_bytes(b"weights")
            m = find_cancer_model("brain", base=Path(temp_dir))
        self.assertFalse(m["localization_ready"])
        self.assertFalse(m["runtime_ready"])

    def test_detector_that_loads_but_predict_fails_is_not_ready(self):
        with TemporaryDirectory() as temp_dir:
            brain_dir = Path(temp_dir) / "brain"
            brain_dir.mkdir()
            (brain_dir / "detector.pt").write_bytes(b"weights")
            with patch("ultralytics.YOLO") as yolo:
                yolo.return_value.task = "detect"
                yolo.return_value.predict.side_effect = RuntimeError("state_dict mismatch")
                m = find_cancer_model("brain", base=Path(temp_dir))
        self.assertFalse(m["localization_ready"])
        self.assertIn("không predict được", m["note"])

    def test_onnx_detector_is_discovered(self):
        with TemporaryDirectory() as temp_dir:
            breast_dir = Path(temp_dir) / "breast"
            breast_dir.mkdir()
            (breast_dir / "detector.onnx").write_bytes(b"onnx-bytes")
            with patch("ultralytics.YOLO") as yolo:
                yolo.return_value.task = "detect"
                m = find_cancer_model("breast", base=Path(temp_dir))
        self.assertTrue(m["localization_ready"])
        self.assertTrue(m["runtime_ready"])
        self.assertEqual(m["kind"], "onnx")

    def test_probe_cache_is_per_kind(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.pt"
            path.write_bytes(b"weights")
            with patch("ultralytics.YOLO") as yolo:
                yolo.return_value.task = "detect"
                yolo.return_value.predict.side_effect = None
                ok_detector, _ = registry.probe_runtime_capability(path, "detector")
            # kind khác không được lấy nhầm kết quả cache của detector
            ok_volume, volume_reason = registry.probe_runtime_capability(path, "volume")
            self.assertTrue(ok_detector)
            self.assertFalse(ok_volume)
            self.assertIn("model 3D", volume_reason)

    def test_garbage_volume_is_not_runtime_ready(self):
        with TemporaryDirectory() as temp_dir:
            brain_dir = Path(temp_dir) / "brain"
            brain_dir.mkdir()
            (brain_dir / "volume.pt2").write_bytes(b"weights")
            (brain_dir / "volume.json").write_text("{}", encoding="utf-8")
            m = find_cancer_model("brain", base=Path(temp_dir))
        self.assertTrue(m["artifact_ready"])
        self.assertFalse(m["volume_ready"])
        self.assertFalse(m["runtime_ready"])
        self.assertIn("volume.pt2", m["note"])

    def test_torch_export_volume_is_runtime_ready(self):
        with TemporaryDirectory() as temp_dir:
            brain_dir = Path(temp_dir) / "brain"
            brain_dir.mkdir()
            exported = torch.export.export(torch.nn.Identity(), (torch.zeros(1, 1, 8, 8, 8),))
            torch.export.save(exported, str(brain_dir / "volume.pt2"))
            valid_manifest = {
                "task": "volume_classification",
                "class_labels": ["normal", "tumor"],
                "input_shape": [8, 8, 8],
                "mask_threshold": 0.5,
                "target": "brain",
                "input_modalities": ["image"],
                "segmentation_labels": [],
                "segmentation_activation": "sigmoid"
            }
            (brain_dir / "volume.json").write_text(json.dumps(valid_manifest), encoding="utf-8")
            m = find_cancer_model("brain", base=Path(temp_dir))
        self.assertTrue(m["volume_ready"])
        self.assertTrue(m["runtime_ready"])

    def test_generic_manifest_stays_paired_with_generic_volume_checkpoint(self):
        with TemporaryDirectory() as temp_dir:
            kidney_dir = Path(temp_dir) / "kidney" / "ct"
            kidney_dir.mkdir(parents=True)
            (kidney_dir / "volume.pt2").write_bytes(b"not-loaded")
            (kidney_dir / "volume.json").write_text(
                json.dumps(
                    {
                        "task": "volume_classification",
                        "class_labels": ["normal", "tumor"],
                        "input_shape": [16, 16, 16],
                    }
                ),
                encoding="utf-8",
            )
            specific_manifest = kidney_dir / "kidney_volume_model.json"
            specific_manifest.write_text(
                json.dumps({"task": "volume_segmentation", "target": "kidney", "input_shape": [128, 128, 128]}),
                encoding="utf-8",
            )

            paths = target_model_paths("kidney", Path(temp_dir), "CT")

        self.assertEqual(paths["volume_manifest"], kidney_dir / "volume.json")

    def test_volume_probe_uses_manifest_matching_checkpoint_name(self):
        with TemporaryDirectory() as temp_dir:
            kidney_dir = Path(temp_dir) / "kidney" / "ct"
            kidney_dir.mkdir(parents=True)
            model_path = kidney_dir / "kidney_volume_model.pt2"
            model_path.write_bytes(b"not-loaded")
            (kidney_dir / "volume.json").write_text("{}", encoding="utf-8")
            (kidney_dir / "kidney_volume_model.json").write_text(
                json.dumps(
                    {
                        "task": "volume_segmentation",
                        "target": "kidney",
                        "input_shape": [8, 8, 8],
                        "input_modalities": ["ct"],
                    }
                ),
                encoding="utf-8",
            )

            with patch("medical.volume_inference.load_volume_model"):
                result, reason = registry.probe_runtime_capability(model_path, "volume", target="kidney")

        self.assertTrue(result, reason)

    def test_source_sidecar_names_repo_in_note(self):
        with TemporaryDirectory() as temp_dir:
            brain_dir = Path(temp_dir) / "brain"
            brain_dir.mkdir()
            (brain_dir / "detector.pt").write_bytes(b"weights")
            (brain_dir / "detector.source.json").write_text(
                '{"repo": "owner/repo", "sha256": "abc"}', encoding="utf-8"
            )
            m = find_cancer_model("brain", base=Path(temp_dir))
        self.assertIn("Nguồn detector.pt: owner/repo", m["note"])

    def test_unknown_key_missing(self):
        m = find_cancer_model("unknown-xyz")
        self.assertFalse(m["artifact_ready"])

    def test_modality_subdirectory_is_preferred(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            directory = root / "lung" / "ct"
            directory.mkdir(parents=True)
            (directory / "classifier.pt").write_bytes(b"weights")
            paths = target_model_paths("lung", root, "CT ngực")
            self.assertEqual(paths["classifier"], directory / "classifier.pt")

    def test_known_modality_does_not_fall_back_to_organ_model(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            directory = root / "lung"
            directory.mkdir(parents=True)
            (directory / "classifier.pt").write_bytes(b"weights")
            paths = target_model_paths("lung", root, "X-quang ngực")
            self.assertEqual(paths["directory"], directory / "xray")
            self.assertFalse(paths["classifier"].is_file())


class PrivateCatalogEnvironmentTests(unittest.TestCase):
    def test_registry_reads_configured_local_catalog(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "cancers" / "brain" / "mri" / "classifier.pt"
            checkpoint.parent.mkdir(parents=True)
            payload = b"local-owner-checkpoint"
            checkpoint.write_bytes(payload)
            catalog = root / "private-catalog.json"
            entry = {
                "target": "brain",
                "kind": "classifier",
                "modality": "mri",
                "repo": "owner-managed-local-source",
                "file": "classifier.pt",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "license": "Owner supplied; verified locally",
                "license_evidence": "https://example.org/private-license-evidence",
                "labels": ["normal", "finding"],
                "evaluation": {
                    "dataset": "private-test-fixture",
                    "modality": "mri",
                    "patient_split": True,
                    "metrics": {"sensitivity": 0.8},
                    "report_sha256": "1" * 64,
                    "report_url": "https://example.org/private-evaluation-report",
                },
            }
            catalog.write_text(json.dumps({"entries": [entry]}), encoding="utf-8")

            with patch.dict("os.environ", {"ONCOVISION_MODEL_CATALOG": str(catalog)}):
                result = registry.catalogued_model_entry(
                    checkpoint, "brain", "classifier", "mri", base=root / "cancers"
                )

        self.assertIsNotNone(result)
        self.assertEqual(result["target"], "brain")


if __name__ == "__main__":
    unittest.main()
