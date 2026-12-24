from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.filewriter import dcmwrite

from medical.pipeline import (
    DetectionFinding,
    MedicalImageAnalyzer,
    MedicalImageAnalyzerConfig,
)
from medical.validator import ValidationResult
from medical.volume_inference import VolumeData, VolumeFinding, VolumeInferenceResult


class _FakeValue:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class _FakeTensorRow:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


class _FakeBox:
    def __init__(self, cls_id, conf, xyxy):
        self.cls = [_FakeValue(cls_id)]
        self.conf = [_FakeValue(conf)]
        self.xyxy = [_FakeTensorRow(xyxy)]


class _FakeDetector:
    def __init__(self, results):
        self._results = results

    def predict(self, source, **kwargs):
        return self._results


class MedicalPipelineTests(unittest.TestCase):
    def test_unadmitted_model_files_are_not_probed_or_loaded(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            target_root = root / "models" / "cancers"
            classifier = target_root / "brain" / "mri" / "classifier.pt"
            detector = target_root / "brain" / "mri" / "detector.pt"
            modality_model = root / "models" / "modality_classifier.pt"
            classifier.parent.mkdir(parents=True)
            classifier.touch()
            detector.touch()
            modality_model.parent.mkdir(parents=True, exist_ok=True)
            modality_model.touch()
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=root / "medical.pt",
                    brain_model_path=classifier,
                    modality_model_path=modality_model,
                    target_model_root=target_root,
                    working_dir=root,
                    reports_dir=root / "reports",
                    processed_dir=root / "normalized",
                    overlay_dir=root / "overlay",
                )
            )
            with patch("medical.pipeline.analyzer.validate_medical_analyzer_config", return_value=[]), patch(
                "medical.pipeline.analyzer.probe_runtime_capability"
            ) as probe:
                with self.assertRaises(FileNotFoundError):
                    analyzer.ensure_ready("brain", "mri")
            probe.assert_not_called()

            with patch("medical.pipeline.analyzer.is_cnn_classifier_path", return_value=True), patch(
                "medical.pipeline.analyzer.load_cnn_classifier"
            ) as load_classifier:
                self.assertIsNone(analyzer._load_modality_wrapper())
                self.assertIsNone(analyzer._load_brain_wrapper())
            load_classifier.assert_not_called()
            self.assertIsNone(analyzer._active_detector_path())

    def test_unadmitted_volume_checkpoint_is_rejected_before_runtime_load(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            target_root = root / "models" / "cancers"
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=root / "medical.pt",
                    target_model_root=target_root,
                    working_dir=root,
                    reports_dir=root / "reports",
                    processed_dir=root / "normalized",
                    overlay_dir=root / "overlay",
                )
            )
            paths = analyzer._target_paths("brain", "mri")
            paths["volume_model"].parent.mkdir(parents=True)
            paths["volume_model"].touch()
            paths["volume_manifest"].write_text('{"target":"brain"}', encoding="utf-8")
            validation = ValidationResult(status="success", modality="mri", body_region="brain")
            with patch("medical.pipeline.analyzer.is_catalogued_model", return_value=False), patch(
                "medical.pipeline.analyzer.TorchVolumeRuntime"
            ) as volume_runtime:
                with self.assertRaisesRegex(ValueError, "UNADMITTED_3D_MODEL"):
                    analyzer._analyze_volume(
                        root / "scan.nii",
                        validation=validation,
                        patient_code="TEST",
                        case_id=None,
                        requested_target_key="brain",
                        progress_callback=None,
                        started_at=0.0,
                    )
            volume_runtime.assert_not_called()

    def test_segmentation_polygon_is_exported_as_binary_mask(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=root / "model.pt",
                    working_dir=root,
                    reports_dir=root / "reports",
                    processed_dir=root / "normalized",
                    overlay_dir=root / "overlay",
                )
            )
            path = analyzer._write_segmentation_mask(
                (40, 40, 3),
                [DetectionFinding("lesion", 0.9, (5, 5, 30, 30), ((5, 5), (30, 5), (15, 30)))],
                patient_code="BNMASK",
            )
            self.assertIsNotNone(path)
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(mask.shape, (40, 40))
            self.assertGreater(int(mask.sum()), 0)

    def test_video_samples_are_aggregated_and_keep_frame_location(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=root / "model.pt",
                    working_dir=root,
                    reports_dir=root / "reports",
                    processed_dir=root / "normalized",
                    overlay_dir=root / "overlay",
                    video_sample_frames=2,
                ),
                detector_backend=_FakeDetector(
                    [SimpleNamespace(names={0: "lesion"}, boxes=[_FakeBox(0, 0.9, [5, 5, 20, 20])])]
                ),
            )
            samples = [
                (0, 0.0, np.zeros((24, 32, 3), dtype=np.uint8)),
                (9, 0.9, np.full((24, 32, 3), 100, dtype=np.uint8)),
            ]
            normalized = root / "representative.jpg"
            validation = ValidationResult(status="success", modality="endoscopy", body_region="stomach")
            with patch("medical.pipeline.video_analysis.sample_medical_video_frames", return_value=samples):
                result = analyzer._run_video_samples(
                    root / "case.mp4",
                    normalized,
                    validation,
                    analyzer._get_modality_profile("endoscopy"),
                )
            detections = result[2]
            self.assertEqual(result[6], 2)
            self.assertEqual(detections[0].frame_index, 0)
            self.assertEqual(detections[0].timestamp_seconds, 0.0)
            self.assertTrue(normalized.is_file())

    def test_segment_detector_preserves_polygon_coordinates(self) -> None:
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("model.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            ),
            detector_backend=_FakeDetector([]),
        )
        result = SimpleNamespace(
            names={0: "lesion"},
            boxes=[_FakeBox(0, 0.9, [1, 2, 20, 30])],
            masks=SimpleNamespace(xy=[np.asarray([[1.2, 2.1], [20.0, 2.0], [10.0, 30.0]])]),
        )
        analyzer._detector_backend = _FakeDetector([result])
        findings = analyzer._detect_with_backend(np.zeros((40, 40, 3), dtype=np.uint8))
        self.assertEqual(findings[0].segmentation, ((1, 2), (20, 2), (10, 30)))

    def test_analyze_brain_volume_uses_3d_runtime_and_preserves_coordinates(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "brain.nii.gz"
            source.write_bytes(b"volume")
            model_path = root / "brain_volume_model.pt2"
            manifest_path = root / "brain_volume_model.json"
            model_path.write_bytes(b"model")
            manifest_path.write_text("{}", encoding="utf-8")
            config = MedicalImageAnalyzerConfig(
                model_path=root / "brain_classifier.pt",
                brain_model_path=root / "brain_classifier.pt",
                working_dir=root / "work",
                reports_dir=root / "reports",
                processed_dir=root / "normalized",
                overlay_dir=root / "overlay",
                volume_model_path=model_path,
                volume_manifest_path=manifest_path,
            )
            analyzer = MedicalImageAnalyzer(config=config)
            analyzer._is_catalogued_model = lambda *_args, **_kwargs: True
            analyzer.validate_input = lambda _: ValidationResult(status="success", modality="mri", body_region="brain")
            finding = VolumeFinding(
                label="glioma",
                confidence=0.91,
                bbox_voxel=(2, 3, 4, 8, 9, 10),
                bbox_mm=(2.0, 3.0, 4.0, 8.0, 9.0, 10.0),
                voxel_count=216,
                volume_mm3=216.0,
            )
            inference = VolumeInferenceResult(
                predictions=({"label": "glioma", "confidence": 0.91},),
                findings=(finding,),
                mask=np.ones((12, 12, 12), dtype=bool),
            )
            analyzer._volume_runtime = SimpleNamespace(
                manifest=SimpleNamespace(target="brain", input_modalities=("image",)),
                predict=lambda _: inference,
            )
            volume = VolumeData(
                array=np.ones((12, 12, 12), dtype=np.float32),
                spacing_xyz=(1.0, 1.0, 1.0),
                affine=np.eye(4),
            )
            normalized = root / "normalized.png"
            overlay = root / "overlay.png"
            normalized.write_bytes(b"png")
            overlay.write_bytes(b"png")

            with patch("medical.pipeline.volume_analysis.load_medical_volume", return_value=volume), patch(
                "medical.pipeline.volume_analysis.render_volume_overlay", return_value=(normalized, overlay)
            ):
                result = analyzer.analyze_image(source, patient_code="BN3D", target_key="brain")

            self.assertEqual(result.input_dimension, "3d")
            self.assertEqual(result.volume_findings[0]["bbox_voxel"], [2, 3, 4, 8, 9, 10])
            self.assertTrue(result.volume_mask_path.is_file())
            with np.load(result.volume_mask_path) as saved_mask:
                self.assertEqual(saved_mask["mask"].shape, (12, 12, 12))
                self.assertEqual(saved_mask["coordinate_system"].item(), "unknown")
            self.assertTrue(result.report_json_path.is_file())

    def test_detector_only_slot_without_detections_returns_empty(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            detector = root / "models" / "cancers" / "lung" / "xray" / "detector.pt"
            detector.parent.mkdir(parents=True)
            detector.write_bytes(b"detector")
            (detector.parent / "classifier.pt").write_bytes(b"uncatalogued")
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=root / "missing.pt",
                    target_model_root=root / "models" / "cancers",
                    working_dir=root / "work",
                    reports_dir=root / "reports",
                    processed_dir=root / "normalized",
                    overlay_dir=root / "overlay",
                )
            )
            analyzer._active_target_key = "lung"
            analyzer._active_modality = "xray"
            analyzer._runtime_model_path = detector
            backend = SimpleNamespace(predict=lambda **_kwargs: [])
            with patch("medical.pipeline.analyzer.is_catalogued_model", side_effect=lambda path, *_args, **_kwargs: Path(path).resolve() == detector.resolve()), patch.object(
                analyzer, "_load_default_backend", return_value=backend
            ):
                self.assertEqual(analyzer._detect_findings(np.zeros((32, 32, 3), dtype=np.uint8)), [])

    def test_anatomical_volume_labels_are_not_malignant(self) -> None:
        from medical.pipeline.volume_analysis import _is_anatomical_only

        anatomical = [DetectionFinding("liver", 0.99, None), DetectionFinding("spleen", 0.9, None)]
        self.assertTrue(_is_anatomical_only(anatomical))
        self.assertFalse(_is_anatomical_only([DetectionFinding("liver", 0.99, None), DetectionFinding("lesion", 0.8, None)]))
        self.assertFalse(_is_anatomical_only([]))

    def test_brain_fallback_rejects_non_brain_input(self) -> None:
        with TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "lung_ct_input.jpg"
            source.write_bytes(b"x")
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=Path(temp_dir) / "missing.pt",
                    brain_model_path=Path(temp_dir) / "brain.pt",
                    working_dir=Path(temp_dir) / "work",
                    reports_dir=Path(temp_dir) / "reports",
                    processed_dir=Path(temp_dir) / "normalized",
                    overlay_dir=Path(temp_dir) / "overlay",
                ),
            )
            analyzer._brain_fallback_active = True
            analyzer.ensure_ready = lambda *_: Path(temp_dir) / "brain.pt"
            analyzer.validate_input = lambda _: ValidationResult(status="success", body_region="lung")

            with self.assertRaisesRegex(ValueError, "TARGET_MISMATCH"):
                analyzer.analyze_image(source, patient_code="BN100", target_key="brain")

    def test_legacy_brain_mri_model_is_not_used_for_brain_ct(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            brain_model = root / "brain_classifier.pt"
            brain_model.write_bytes(b"weights")
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=brain_model,
                    brain_model_path=brain_model,
                    working_dir=root / "work",
                    reports_dir=root / "reports",
                    processed_dir=root / "normalized",
                    overlay_dir=root / "overlay",
                    target_model_root=root / "cancers",
                )
            )
            with self.assertRaisesRegex(FileNotFoundError, "brain.*ct"):
                analyzer.ensure_ready("brain", "ct")

    def test_analyze_image_generates_overlay_and_reports(self) -> None:
        with TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "lung_ct_input.jpg"
            model_path = Path(temp_dir) / "medical_model.pt"
            target_root = Path(temp_dir) / "cancers"
            (target_root / "lung" / "ct").mkdir(parents=True)
            (target_root / "lung" / "ct" / "classifier.pt").write_bytes(b"weights")
            cv2.imwrite(str(image_path), np.full((120, 160, 3), 200, dtype=np.uint8))
            model_path.write_bytes(b"weights")
            config = MedicalImageAnalyzerConfig(
                model_path=model_path,
                working_dir=Path(temp_dir) / "work",
                reports_dir=Path(temp_dir) / "reports",
                processed_dir=Path(temp_dir) / "normalized",
                overlay_dir=Path(temp_dir) / "overlay",
                image_size=320,
                validation_min_confidence=0.10,
                target_model_root=Path(temp_dir) / "cancers",
            )
            (Path(temp_dir) / "cancers" / "brain" / "ct").mkdir(parents=True, exist_ok=True)
            (Path(temp_dir) / "cancers" / "brain" / "ct" / "classifier.pt").write_bytes(b"weights")
            (Path(temp_dir) / "cancers" / "brain" / "ct" / "detector.pt").write_bytes(b"weights")
            fake_result = SimpleNamespace(names={0: "lesion"}, boxes=[_FakeBox(0, 0.91, [20, 30, 100, 110])])
            analyzer = MedicalImageAnalyzer(config=config, detector_backend=_FakeDetector([fake_result]))
            analyzer._is_catalogued_model = lambda *_args, **_kwargs: True
            # Mock validation to return brain for this test
            analyzer.validate_input = lambda _: ValidationResult(status="success", modality="ct", body_region="brain", body_region_confidence=0.9)
            analyzer.ensure_ready = lambda *_args, **_kwargs: target_root / "brain" / "ct" / "classifier.pt"

            result = analyzer.analyze_image(image_path, patient_code="BN100", case_id=7, target_key="brain")

            self.assertEqual(result.case_id, 7)
            self.assertTrue(result.processed_image.exists())
            self.assertTrue(result.report_json_path.exists())
            self.assertTrue(result.report_md_path.exists())
            # confidence 0.91 > 0.65 → high_suspicion
            self.assertEqual(result.risk_level, "high_suspicion")
            self.assertTrue(result.suspected_malignant)
            self.assertEqual(len(result.detections), 1)
            self.assertIsInstance(result.quality_warnings, list)

    def test_detect_runs_on_raw_source_and_boxes_map_back_to_canvas(self) -> None:
        with TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "ct_input.jpg"
            model_path = Path(temp_dir) / "medical_model.pt"
            target_root = Path(temp_dir) / "cancers"
            (target_root / "lung" / "ct").mkdir(parents=True)
            (target_root / "lung" / "ct" / "classifier.pt").write_bytes(b"weights")
            cv2.imwrite(str(image_path), np.full((120, 160, 3), 180, dtype=np.uint8))
            model_path.write_bytes(b"weights")
            config = MedicalImageAnalyzerConfig(
                model_path=model_path,
                working_dir=Path(temp_dir) / "work",
                reports_dir=Path(temp_dir) / "reports",
                processed_dir=Path(temp_dir) / "normalized",
                overlay_dir=Path(temp_dir) / "overlay",
                image_size=320,
                validation_min_confidence=0.10,
                target_model_root=target_root,
            )
            fake_result = SimpleNamespace(names={0: "lesion"}, boxes=[_FakeBox(0, 0.9, [20, 30, 100, 110])])
            captured: list[tuple[int, ...]] = []

            class _CapturingDetector(_FakeDetector):
                def predict(self, source, **kwargs):
                    array = np.asarray(source)
                    captured.append(array.shape)
                    return super().predict(source, **kwargs)

            analyzer = MedicalImageAnalyzer(config=config, detector_backend=_CapturingDetector([fake_result]))
            # Mock validation to return brain for this test
            analyzer.validate_input = lambda _: ValidationResult(status="success", modality="ct", body_region="brain", body_region_confidence=0.9)
            # Mock ensure_ready to avoid needing real model files
            analyzer.ensure_ready = lambda *_, **__: Path(temp_dir) / "brain.pt"

            result = analyzer.analyze_image(image_path, patient_code="BNRAW", case_id=8, target_key="brain")

            self.assertIn((120, 160, 3), captured)
            self.assertEqual(len(result.detections), 1)
            # thumbnail khong phong to (s=1), dan giua canvas 320 -> offset (80, 100)
            self.assertEqual(result.detections[0].bbox, (100, 130, 180, 210))

            report = json.loads(result.report_json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["coordinate_frame"], "source_image")
            self.assertEqual(report["source_size"], [160, 120])
            self.assertEqual(report["detections"][0]["bbox"], [100, 130, 180, 210])
            self.assertEqual(report["detections"][0]["bbox_source"], [20, 30, 100, 110])
            # bbox là hệ canvas (đã cộng offset), bbox_source mới là hệ ảnh gốc
            self.assertEqual(report["detections"][0]["coordinate_frame"], "normalized_canvas")

    def test_detector_slot_warning_points_to_modality_slot(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            root_detector = root / "cancers" / "brain" / "detector.pt"
            root_detector.parent.mkdir(parents=True)
            root_detector.write_bytes(b"weights")
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=root / "model.pt",
                    working_dir=root / "work",
                    reports_dir=root / "reports",
                    processed_dir=root / "normalized",
                    overlay_dir=root / "overlay",
                    target_model_root=root / "cancers",
                )
            )
            analyzer._active_target_key = "brain"
            analyzer._active_modality = "mri"
            analyzer._detector_backend = None

            warning = analyzer._detector_slot_warning()
            self.assertIsNotNone(warning)
            self.assertIn("admission/hash", warning)
            self.assertIn("mri", warning)

            slot_detector = root / "cancers" / "brain" / "mri" / "detector.pt"
            slot_detector.parent.mkdir()
            slot_detector.write_bytes(b"weights")
            with patch.object(analyzer, "_is_catalogued_model", return_value=True):
                self.assertIsNone(analyzer._detector_slot_warning())

            slot_detector.unlink()
            analyzer._detector_backend = object()
            self.assertIsNone(analyzer._detector_slot_warning())

    def test_dicom_series_requires_matching_3d_model(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "series"
            root.mkdir()
            model_path = Path(temp_dir) / "medical_model.pt"
            # Do NOT create the model file - it should be missing to trigger MISSING_3D_MODEL

            def make_dicom(path: Path, value: int) -> None:
                file_meta = FileMetaDataset()
                file_meta.MediaStorageSOPClassUID = pydicom.uid.generate_uid()
                file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
                file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
                file_meta.ImplementationClassUID = pydicom.uid.generate_uid()
                dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
                dataset.Rows = 16
                dataset.Columns = 16
                dataset.SamplesPerPixel = 1
                dataset.PhotometricInterpretation = "MONOCHROME2"
                dataset.BitsAllocated = 16
                dataset.BitsStored = 16
                dataset.HighBit = 15
                dataset.PixelRepresentation = 0
                dataset.Modality = "CT"
                dataset.SeriesDescription = "CT sọ não"
                dataset.BodyPartExamined = "BRAIN"
                dataset.PixelData = np.full((16, 16), value, dtype=np.uint16).tobytes()
                dcmwrite(path, dataset, little_endian=True, implicit_vr=False)

            make_dicom(root / "slice_001.dcm", 10)
            make_dicom(root / "slice_002.dcm", 20)
            make_dicom(root / "slice_003.dcm", 30)

            config = MedicalImageAnalyzerConfig(
                model_path=model_path,
                working_dir=Path(temp_dir) / "work",
                reports_dir=Path(temp_dir) / "reports",
                processed_dir=Path(temp_dir) / "normalized",
                overlay_dir=Path(temp_dir) / "overlay",
                image_size=320,
                validation_min_confidence=0.10,
            )
            analyzer = MedicalImageAnalyzer(config=config, detector_backend=_FakeDetector([]))
            # Mock _target_paths to return a non-existent path to trigger MISSING_3D_MODEL
            original_target_paths = analyzer._target_paths
            analyzer._target_paths = lambda target_key, modality: {
                "volume_model": Path(temp_dir) / "missing_volume.pt2",
                "volume_manifest": Path(temp_dir) / "missing_volume.json",
                "directory": Path(temp_dir),
            }

            try:
                with self.assertRaisesRegex(ValueError, "MISSING_3D_MODEL"):
                    analyzer.analyze_image(root, patient_code="BN100", case_id=7, target_key="brain")
            finally:
                analyzer._target_paths = original_target_paths

    def test_empty_detector_result_falls_back_to_classifier(self) -> None:
        class _Wrapper:
            def predict(self, image, **kwargs):
                return [{"label": "normal", "confidence": 0.42}]

        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            ),
            detector_backend=_FakeDetector([]),
        )
        analyzer._load_cnn_wrapper = lambda: _Wrapper()

        findings = analyzer._detect_findings(np.zeros((32, 32, 3), dtype=np.uint8))

        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].label, "normal")
        self.assertAlmostEqual(findings[0].confidence, 0.42)

    def test_classify_findings_does_not_treat_no_label_as_negative_diagnosis(self) -> None:
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            ),
            detector_backend=_FakeDetector([]),
        )

        risk_level, suspected_malignant, recommendation, average_confidence = analyzer._classify_findings([])

        self.assertEqual(risk_level, "uncertain")
        self.assertFalse(suspected_malignant)
        self.assertEqual(average_confidence, 0.0)
        self.assertIn("nhân viên y tế", recommendation)

    def test_classify_findings_does_not_infer_malignancy_from_model_score(self) -> None:
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            ),
            detector_backend=_FakeDetector([]),
        )
        findings = [DetectionFinding(label="lesion", confidence=0.6, bbox=(1, 2, 3, 4))]

        risk_level, suspected_malignant, recommendation, average_confidence = analyzer._classify_findings(findings)

        # confidence 0.6 trong vùng 35-65% → indeterminate
        self.assertEqual(risk_level, "indeterminate")
        self.assertFalse(suspected_malignant)
        self.assertAlmostEqual(average_confidence, 0.6)
        self.assertIn("nhân viên y tế", recommendation)

    def test_classify_findings_keeps_clinical_assessment_unreviewed(self) -> None:
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
                certainty_threshold=0.8,
            ),
            detector_backend=_FakeDetector([]),
        )
        findings = [DetectionFinding(label="lesion", confidence=0.5, bbox=(1, 2, 3, 4))]

        risk_level, suspected_malignant, recommendation, average_confidence = analyzer._classify_findings(findings)

        # confidence 0.5 trong vùng 35-65% → indeterminate
        self.assertEqual(risk_level, "indeterminate")
        self.assertFalse(suspected_malignant)
        self.assertEqual(average_confidence, 0.5)
        self.assertIn("nhân viên y tế", recommendation)

    def test_evaluate_image_quality_returns_warning_for_dark_image(self) -> None:
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            ),
            detector_backend=_FakeDetector([]),
        )

        # Với modality=None (camera image), ảnh đen → báo "quá tối"
        warnings = analyzer._evaluate_image_quality(np.zeros((128, 128, 3), dtype=np.uint8), modality=None)

        self.assertTrue(warnings)
        self.assertTrue(any("quá tối" in warning for warning in warnings))

    def test_evaluate_image_quality_skips_brightness_for_ct(self) -> None:
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            ),
            detector_backend=_FakeDetector([]),
        )

        # Với modality=ct, ảnh đen KHÔNG báo "quá tối" vì CT có nền đen là bình thường
        warnings = analyzer._evaluate_image_quality(np.zeros((128, 128, 3), dtype=np.uint8), modality="ct")

        self.assertFalse(any("quá tối" in warning for warning in warnings))

    def test_prepare_image_for_analysis_uses_modality_specific_preprocessing(self) -> None:
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            ),
            detector_backend=_FakeDetector([]),
        )
        base = np.tile(np.linspace(60, 90, 64, dtype=np.uint8), (64, 1)).astype(np.uint8)
        base = np.repeat(base[:, :, None], 3, axis=2)

        processed = analyzer._prepare_image_for_analysis(base, modality="mammogram")

        self.assertEqual(processed.shape, base.shape)
        self.assertFalse(np.array_equal(processed, base))

    def test_get_modality_thresholds_returns_stricter_ultrasound_profile(self) -> None:
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            ),
            detector_backend=_FakeDetector([]),
        )

        ct_profile = analyzer._get_modality_profile("ct")
        ultrasound_profile = analyzer._get_modality_profile("ultrasound")

        self.assertGreater(ultrasound_profile["certainty_threshold"], ct_profile["certainty_threshold"])
        self.assertGreater(ultrasound_profile["medium_threshold"], ct_profile["medium_threshold"])

    def test_ensure_ready_accepts_admitted_target_modality_model(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "cancers" / "lung" / "ct" / "classifier.pt"
            model_path.parent.mkdir(parents=True)
            model_path.write_bytes(b"weights")
            config = MedicalImageAnalyzerConfig(
                model_path=root / "medical_7_cancers.pt",
                target_model_root=root / "cancers",
                working_dir=root / "work",
                reports_dir=root / "reports",
                processed_dir=root / "normalized",
                overlay_dir=root / "overlay",
            )
            with patch("medical.pipeline.analyzer.catalogued_model_entry", return_value={"labels": ["lesion"]}), patch(
                "medical.pipeline.analyzer.probe_runtime_capability", return_value=(True, "")
            ):
                resolved = MedicalImageAnalyzer(config=config, detector_backend=_FakeDetector([])).ensure_ready(
                    "lung", "ct"
                )

        self.assertEqual(resolved, model_path)

    def test_unadmitted_generic_fallback_path_is_rejected(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pretrained_dir = Path(temp_dir) / "models" / "pretrained"
            pretrained_dir.mkdir(parents=True, exist_ok=True)
            fallback_model = pretrained_dir / "medical_fallback.pt"
            fallback_model.write_bytes(b"weights")
            config = MedicalImageAnalyzerConfig(
                model_path=Path(temp_dir) / "missing.pt",
                working_dir=Path(temp_dir) / "work",
                reports_dir=Path(temp_dir) / "reports",
                processed_dir=Path(temp_dir) / "normalized",
                overlay_dir=Path(temp_dir) / "overlay",
                fallback_model_path=fallback_model,
                allow_fallback_model=True,
            )

            with self.assertRaisesRegex(FileNotFoundError, "target.*modality"):
                MedicalImageAnalyzer(config=config, detector_backend=_FakeDetector([])).ensure_ready()

    def test_detect_findings_returns_topk_cnn_classes(self) -> None:
        """Test _detect_findings trả về top-k classes từ CNN wrapper.

        Note: Pipeline có confidence threshold mặc định 0.3 nên chỉ predictions
        >= 0.3 mới được trả về. Test này dùng predictions có confidence cao
        để đảm bảo vượt qua threshold.
        """
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
                analyze_topk=3,
            ),
        )
        fake_wrapper = SimpleNamespace(
            predict=lambda source, **kw: [
                {"label": "glioma", "confidence": 0.7, "probabilities": {}},
                {"label": "meningioma", "confidence": 0.5, "probabilities": {}},
                {"label": "pituitary", "confidence": 0.35, "probabilities": {}},
            ]
        )
        analyzer._load_cnn_wrapper = lambda: fake_wrapper  # type: ignore[assignment]

        findings = analyzer._detect_findings(np.zeros((64, 64, 3), dtype=np.uint8))

        self.assertEqual(len(findings), 3)
        labels = [item.label for item in findings]
        self.assertIn("glioma", labels)
        self.assertAlmostEqual(findings[0].confidence, 0.7)

    def test_detect_findings_auto_loads_configured_detector_and_clamps_bbox(self) -> None:
        with TemporaryDirectory() as temp_dir:
            target_root = Path(temp_dir) / "cancers"
            detector_path = target_root / "brain" / "mri" / "detector.pt"
            detector_path.parent.mkdir(parents=True)
            detector_path.write_bytes(b"weights")
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=Path(temp_dir) / "classifier.pt",
                    working_dir=Path(temp_dir) / "work",
                    reports_dir=Path(temp_dir) / "reports",
                    processed_dir=Path(temp_dir) / "normalized",
                    overlay_dir=Path(temp_dir) / "overlay",
                    target_model_root=target_root,
                )
            )
            analyzer._active_target_key = "brain"
            analyzer._active_modality = "mri"
            analyzer._is_catalogued_model = lambda *_args, **_kwargs: True
            result = SimpleNamespace(names={0: "lesion"}, boxes=[_FakeBox(0, 0.91, [-5, 4, 90, 80])])
            analyzer._load_default_backend = lambda: _FakeDetector([result])  # type: ignore[method-assign]
            analyzer._load_cnn_wrapper = lambda: None  # type: ignore[method-assign]
            analyzer._load_classifier = lambda: SimpleNamespace(predict=lambda *_args, **_kwargs: [])  # type: ignore[method-assign]

            findings = analyzer._detect_findings(np.zeros((64, 64, 3), dtype=np.uint8))

        # Bbox bị clamp từ [-5, 4, 90, 80] trên ảnh 64x64 → (0, 4, 64, 64)
        # Clamp dùng width/height (không -1) vì xyxy cho phép x2=width, y2=height
        self.assertEqual(findings[0].bbox, (0, 4, 64, 64))
        # Bbox bị clamp nên không đáng tin
        self.assertFalse(findings[0].bbox_reliable)
        self.assertIsNotNone(analyzer._detector_backend)

    def test_detect_findings_falls_back_to_classifier_when_detector_empty(self) -> None:
        """Detector không thấy gì vẫn phải thử classifier nếu classifier không phải CNN wrapper."""
        with TemporaryDirectory() as temp_dir:
            detector_path = Path(temp_dir) / "brain_detector.pt"
            detector_path.write_bytes(b"weights")
            classifier_path = Path(temp_dir) / "classifier.pt"
            classifier_path.write_bytes(b"weights")
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=classifier_path,
                    working_dir=Path(temp_dir) / "work",
                    reports_dir=Path(temp_dir) / "reports",
                    processed_dir=Path(temp_dir) / "normalized",
                    overlay_dir=Path(temp_dir) / "overlay",
                    yolo_model_path=detector_path,
                )
            )
            analyzer._load_default_backend = lambda: _FakeDetector([])  # type: ignore[method-assign]
            analyzer._load_cnn_wrapper = lambda: None  # type: ignore[method-assign]
            analyzer._load_classifier = lambda: SimpleNamespace(  # type: ignore[method-assign]
                predict=lambda source, top_k=3: [SimpleNamespace(label="glioma", confidence=0.8)]
            )

            findings = analyzer._detect_findings(np.zeros((64, 64, 3), dtype=np.uint8))

        self.assertEqual([(f.label, f.confidence) for f in findings], [("glioma", 0.8)])

    def test_normalize_bbox_rejects_zero_area_box(self) -> None:
        bbox, reliable = MedicalImageAnalyzer._normalize_bbox([4, 4, 4, 10], (20, 20, 3))
        self.assertIsNone(bbox)
        self.assertFalse(reliable)  # Box diện tích 0 → không đáng tin

    def test_normalize_bbox_ultralytics_xyxy_already_in_original_space(self) -> None:
        # Ultralytics boxes.xyxy đã ở tọa độ ảnh gốc, không cần scale từ imgsz.
        # Bbox [336, 299, 394, 359] trên ảnh 512x512 nên được coi là đáng tin
        # vì nằm hoàn toàn trong ảnh — không có heuristic scale nữa.
        bbox, reliable = MedicalImageAnalyzer._normalize_bbox(
            [336, 299, 394, 359], (512, 512, 3)
        )
        self.assertEqual(bbox, (336, 299, 394, 359))
        self.assertTrue(reliable)

    def test_normalize_bbox_reliable_when_inside_image(self) -> None:
        # Bbox [100, 100, 200, 200] trên ảnh 512x512 — nằm trong ảnh, đáng tin
        bbox, reliable = MedicalImageAnalyzer._normalize_bbox(
            [100, 100, 200, 200], (512, 512, 3)
        )
        self.assertEqual(bbox, (100, 100, 200, 200))
        self.assertTrue(reliable)

    def test_normalize_bbox_clamps_coords_exceeding_image(self) -> None:
        # Bbox [215, 458, 392, 576] trên ảnh 512x512
        # 576 > 512 nên bị clamp → không đáng tin
        bbox, reliable = MedicalImageAnalyzer._normalize_bbox(
            [215, 458, 392, 576], (512, 512, 3)
        )
        self.assertIsNotNone(bbox)
        self.assertFalse(reliable)
        # Tọa độ y2 bị clamp về 512 (width/height, không -1)
        self.assertEqual(bbox[3], 512)

    def test_normalize_bbox_reliable_when_touching_edge(self) -> None:
        # Bbox [151, 394, 328, 512] trên ảnh 512x512 — y2 = height (chạm mép dưới)
        # xyxy cho phép x2=width, y2=height → KHÔNG bị clamp, đáng tin
        bbox, reliable = MedicalImageAnalyzer._normalize_bbox(
            [151, 394, 328, 512], (512, 512, 3)
        )
        self.assertEqual(bbox, (151, 394, 328, 512))
        self.assertTrue(reliable)

    def test_normalize_bbox_entirely_outside_image(self) -> None:
        # Bbox hoàn toàn ngoài ảnh [700, 800, 800, 900] trên ảnh 512x512
        # Sau clamp về width/height → diện tích 0 → trả về (None, False)
        bbox, reliable = MedicalImageAnalyzer._normalize_bbox(
            [700, 800, 800, 900], (512, 512, 3)
        )
        self.assertIsNone(bbox)
        self.assertFalse(reliable)

    def test_detect_findings_keeps_detection_without_bbox_when_outside_image(self) -> None:
        # Detection có conf=0.9 nhưng bbox hoàn toàn ngoài ảnh
        # Vẫn xuất hiện trong detections với bbox=None, bbox_reliable=False
        # và vẫn tính vào risk_level
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("model.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            ),
            detector_backend=_FakeDetector([]),
        )
        result = SimpleNamespace(
            names={0: "lesion"},
            boxes=[_FakeBox(0, 0.9, [700, 800, 800, 900])],  # hoàn toàn ngoài ảnh 512x512
        )
        # Gán trực tiếp detector đã có kết quả
        analyzer._detector_backend = _FakeDetector([result])
        analyzer._load_cnn_wrapper = lambda: None  # type: ignore[method-assign]

        # Tạo ảnh 512x512 để _normalize_bbox dùng shape này
        findings = analyzer._detect_findings(np.zeros((512, 512, 3), dtype=np.uint8))

        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].label, "lesion")
        self.assertAlmostEqual(findings[0].confidence, 0.9)
        self.assertIsNone(findings[0].bbox)
        self.assertFalse(findings[0].bbox_reliable)

        # Vẫn tính vào _classify_findings
        risk_level, suspected_malignant, recommendation, avg_conf = (
            analyzer._classify_findings(findings)
        )
        self.assertEqual(avg_conf, 0.9)
        self.assertIn(risk_level, ("low_suspicion", "indeterminate", "high_suspicion"))

    def test_evaluate_image_quality_uses_tissue_mask_for_mri_blur(self) -> None:
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            )
        )
        # Tạo ảnh MRI giả: nền đen + vùng mô sáng rõ nét
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        # Vẽ một hình chữ nhật sáng ở giữa (mô não)
        img[100:400, 100:400] = 128
        # Vẽ cạnh sắc nét (sẽ có blur score cao khi tính trên vùng mô)
        img[100, 100:400] = 200
        img[399, 100:400] = 200
        img[100:400, 100] = 200
        img[100:400, 399] = 200

        warnings = analyzer._evaluate_image_quality(img, modality="mri")
        # Với vùng mô có cạnh sắc nét, blur score nên >= threshold
        # Không nên có warning "ảnh mờ"
        blur_warnings = [w for w in warnings if "mờ" in w.lower() or "blur" in w.lower()]
        self.assertEqual(len(blur_warnings), 0, f"Không nên cảnh báo mờ cho ảnh có cạnh sắc: {warnings}")

    def test_evaluate_image_quality_mri_dark_background_no_brightness_warning(self) -> None:
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            )
        )
        # Ảnh MRI với nền đen và vùng mô sáng
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        img[150:350, 150:350] = 100

        warnings = analyzer._evaluate_image_quality(img, modality="mri")
        # Không nên có warning "quá tối" vì nền đen là bình thường cho MRI
        brightness_warnings = [w for w in warnings if "tối" in w.lower() or "sáng" in w.lower()]
        self.assertEqual(len(brightness_warnings), 0, f"Không nên cảnh báo độ sáng cho MRI có nền đen: {warnings}")

    def test_detector_backend_rejects_non_localization_task(self) -> None:
        with self.assertRaisesRegex(ValueError, "detect hoặc segment"):
            MedicalImageAnalyzer._validate_detector_backend(SimpleNamespace(task="classify", names={0: "glioma"}))

    def test_detector_backend_rejects_common_object_model(self) -> None:
        names = dict(enumerate(["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck"] + [f"class-{index}" for index in range(20)]))
        with self.assertRaisesRegex(ValueError, "vật thể phổ thông"):
            MedicalImageAnalyzer._validate_detector_backend(SimpleNamespace(task="detect", names=names))

    def test_detector_backend_rejects_head_nc_mismatch(self) -> None:
        # Checkpoint COCO doi ten nhan: names co 2 nhan y khoa nhung head van 80 lop.
        backend = SimpleNamespace(
            task="detect",
            names={0: "tumor", 1: "normal"},
            model=SimpleNamespace(model=[SimpleNamespace(), SimpleNamespace(nc=80)]),
        )
        with self.assertRaisesRegex(ValueError, "head có 80 lớp"):
            MedicalImageAnalyzer._validate_detector_backend(backend)

    def test_detector_backend_accepts_matching_head_nc(self) -> None:
        backend = SimpleNamespace(
            task="detect",
            names={0: "tumor", 1: "normal"},
            model=SimpleNamespace(model=[SimpleNamespace(nc=2)]),
        )
        MedicalImageAnalyzer._validate_detector_backend(backend)  # không raise

    def test_e2e_bbox_iou_with_fake_detector(self) -> None:
        # Test end-to-end: tạo ảnh với hình chữ nhật sáng ở vị trí biết trước,
        # dùng fake detector trả về bbox đúng, kiểm tra IoU >= 0.5.
        with TemporaryDirectory() as temp_dir:
            detector_path = Path(temp_dir) / "brain_detector.pt"
            detector_path.write_bytes(b"weights")
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=Path(temp_dir) / "classifier.pt",
                    working_dir=Path(temp_dir) / "work",
                    reports_dir=Path(temp_dir) / "reports",
                    processed_dir=Path(temp_dir) / "normalized",
                    overlay_dir=Path(temp_dir) / "overlay",
                    yolo_model_path=detector_path,
                )
            )
            # Ground truth: bbox [150, 150, 350, 350] trên ảnh 512x512
            gt_x1, gt_y1, gt_x2, gt_y2 = 150, 150, 350, 350
            # Fake detector trả về bbox đúng ở tọa độ ảnh gốc
            result = SimpleNamespace(names={0: "lesion"}, boxes=[_FakeBox(0, 0.9, [gt_x1, gt_y1, gt_x2, gt_y2])])
            analyzer._detector_backend = _FakeDetector([result])
            analyzer._load_cnn_wrapper = lambda: None  # type: ignore[method-assign]

            img = np.zeros((512, 512, 3), dtype=np.uint8)
            findings = analyzer._detect_findings(img)

            self.assertEqual(len(findings), 1)
            self.assertIsNotNone(findings[0].bbox)
            det = findings[0].bbox
            # Tính IoU giữa bbox trả về và ground truth
            ix1 = max(gt_x1, det[0])
            iy1 = max(gt_y1, det[1])
            ix2 = min(gt_x2, det[2])
            iy2 = min(gt_y2, det[3])
            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = (gt_x2 - gt_x1) * (gt_y2 - gt_y1) + (det[2] - det[0]) * (det[3] - det[1]) - intersection
            iou = intersection / union if union > 0 else 0.0
            self.assertGreaterEqual(iou, 0.5, f"IoU quá thấp: {iou:.3f}, bbox: {det}, gt: ({gt_x1},{gt_y1},{gt_x2},{gt_y2})")
            self.assertTrue(findings[0].bbox_reliable)

    def test_e2e_bbox_iou_various_image_sizes(self) -> None:
        # Test end-to-end với nhiều kích thước ảnh khác nhau (512, 640, 1024, không vuông).
        sizes = [
            (512, 512),
            (640, 640),
            (1024, 1024),
            (384, 512),  # Không vuông
        ]
        for height, width in sizes:
            with self.subTest(height=height, width=width):
                with TemporaryDirectory() as temp_dir:
                    detector_path = Path(temp_dir) / "brain_detector.pt"
                    detector_path.write_bytes(b"weights")
                    analyzer = MedicalImageAnalyzer(
                        config=MedicalImageAnalyzerConfig(
                            model_path=Path(temp_dir) / "classifier.pt",
                            working_dir=Path(temp_dir) / "work",
                            reports_dir=Path(temp_dir) / "reports",
                            processed_dir=Path(temp_dir) / "normalized",
                            overlay_dir=Path(temp_dir) / "overlay",
                            yolo_model_path=detector_path,
                        )
                    )
                    # Ground truth: bbox ở giữa ảnh, chiếm 1/4 kích thước
                    gt_x1 = width // 4
                    gt_y1 = height // 4
                    gt_x2 = 3 * width // 4
                    gt_y2 = 3 * height // 4
                    result = SimpleNamespace(names={0: "lesion"}, boxes=[_FakeBox(0, 0.9, [gt_x1, gt_y1, gt_x2, gt_y2])])
                    analyzer._detector_backend = _FakeDetector([result])
                    analyzer._load_cnn_wrapper = lambda: None  # type: ignore[method-assign]

                    img = np.zeros((height, width, 3), dtype=np.uint8)
                    findings = analyzer._detect_findings(img)

                    self.assertEqual(len(findings), 1)
                    self.assertIsNotNone(findings[0].bbox)
                    det = findings[0].bbox
                    # Tính IoU
                    ix1 = max(gt_x1, det[0])
                    iy1 = max(gt_y1, det[1])
                    ix2 = min(gt_x2, det[2])
                    iy2 = min(gt_y2, det[3])
                    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    union = (gt_x2 - gt_x1) * (gt_y2 - gt_y1) + (det[2] - det[0]) * (det[3] - det[1]) - intersection
                    iou = intersection / union if union > 0 else 0.0
                    self.assertGreaterEqual(iou, 0.5, f"IoU quá thấp: {iou:.3f} với ảnh {height}x{width}")

    def test_blur_threshold_distinguishes_sharp_from_blurred_mri(self) -> None:
        # Test blur threshold phân biệt được ảnh sắc nét và ảnh mờ có chủ ý.
        analyzer = MedicalImageAnalyzer(
            config=MedicalImageAnalyzerConfig(
                model_path=Path("medical_7_cancers.pt"),
                working_dir=Path("output/medical"),
                reports_dir=Path("output/medical/reports"),
                processed_dir=Path("output/medical/normalized_images"),
                overlay_dir=Path("output/medical/processed_images"),
            )
        )
        # Ảnh MRI sắc nét: nền đen + vùng mô có cạnh sắc
        sharp_img = np.zeros((512, 512, 3), dtype=np.uint8)
        sharp_img[100:400, 100:400] = 128
        sharp_img[100, 100:400] = 200
        sharp_img[399, 100:400] = 200
        sharp_img[100:400, 100] = 200
        sharp_img[100:400, 399] = 200

        sharp_warnings = analyzer._evaluate_image_quality(sharp_img, modality="mri")
        sharp_blur = [w for w in sharp_warnings if "mờ" in w.lower() or "blur" in w.lower()]
        self.assertEqual(len(sharp_blur), 0, f"Anh sắc nét không nên bị cảnh báo mờ: {sharp_warnings}")

        # Ảnh MRI mờ: làm mờ Gaussian mạnh
        blurred_img = cv2.GaussianBlur(sharp_img, (51, 51), 0)
        blurred_warnings = analyzer._evaluate_image_quality(blurred_img, modality="mri")
        blurred_blur = [w for w in blurred_warnings if "mờ" in w.lower() or "blur" in w.lower()]
        self.assertGreater(len(blurred_blur), 0, "Anh mờ có chủ ý nên bị cảnh báo mờ")

    def test_detection_payloads_include_bbox_image_size(self) -> None:
        # Test _detection_payloads ghi rõ bbox_image_size và bbox_source_image_size
        from medical.pipeline import DetectionFinding

        report_det = DetectionFinding(
            label="tumor", confidence=0.8,
            bbox=(100, 100, 200, 200),  # canvas 640-space
            bbox_reliable=True,
        )
        source_det = DetectionFinding(
            label="tumor", confidence=0.8,
            bbox=(75, 75, 150, 150),  # source 512-space
            bbox_reliable=True,
        )
        payloads = MedicalImageAnalyzer._detection_payloads(
            report_detections=[report_det],
            source_frame_detections=[source_det],
            coordinate_frame="normalized_canvas",
            source_size=[512, 512],
            canvas_size=[640, 640],
        )
        self.assertEqual(len(payloads), 1)
        p = payloads[0]
        # bbox là canvas 640-space
        self.assertEqual(p["bbox"], [100, 100, 200, 200])
        self.assertEqual(p["bbox_image_size"], [640, 640])
        # bbox_source là source 512-space
        self.assertEqual(p["bbox_source"], [75, 75, 150, 150])
        self.assertEqual(p["bbox_source_image_size"], [512, 512])

    def test_detection_payloads_source_frame_only(self) -> None:
        # Test khi không có source_frame_detections và không có source_size
        # bbox_source và bbox_source_image_size đều None
        from medical.pipeline import DetectionFinding

        det = DetectionFinding(
            label="tumor", confidence=0.8,
            bbox=(100, 100, 200, 200),
            bbox_reliable=True,
        )
        payloads = MedicalImageAnalyzer._detection_payloads(
            report_detections=[det],
            source_frame_detections=None,
            coordinate_frame="normalized_canvas",
            source_size=None,
            canvas_size=[640, 640],
        )
        self.assertEqual(len(payloads), 1)
        p = payloads[0]
        self.assertEqual(p["bbox"], [100, 100, 200, 200])
        self.assertEqual(p["bbox_image_size"], [640, 640])
        # Không có source frame và không có source_size → bbox_source = None
        self.assertIsNone(p["bbox_source"])
        self.assertIsNone(p["bbox_source_image_size"])

    def test_detection_payloads_video_case(self) -> None:
        # Test video/DICOM case: có source_size nhưng không có source_frame_detections
        # (raw_image decode thất bại) → bbox_source = None, bbox_source_image_size = None
        from medical.pipeline import DetectionFinding

        det = DetectionFinding(
            label="lesion", confidence=0.9,
            bbox=(215, 458, 392, 576),  # canvas 640-space
            bbox_reliable=True,
        )
        payloads = MedicalImageAnalyzer._detection_payloads(
            report_detections=[det],
            source_frame_detections=None,
            coordinate_frame="normalized_canvas",
            source_size=[512, 512],  # raw video frame size
            canvas_size=[640, 640],
        )
        self.assertEqual(len(payloads), 1)
        p = payloads[0]
        # bbox là canvas coordinates
        self.assertEqual(p["bbox"], [215, 458, 392, 576])
        self.assertEqual(p["bbox_image_size"], [640, 640])
        # Không có source frame → bbox_source = None
        self.assertIsNone(p["bbox_source"])
        self.assertIsNone(p["bbox_source_image_size"])
        # coordinate_frame vẫn là normalized_canvas
        self.assertEqual(p["coordinate_frame"], "normalized_canvas")
    def test_detection_payloads_edge_touching_bbox(self) -> None:
        # Bbox chạm mép dưới (y2=512) trong hệ source 512x512.
        # Sau map sang canvas 640x640: +64 offset -> [215,458,392,576].
        # 576 thuộc hệ canvas 640, hợp lệ; bbox_source [151,394,328,512] thuộc hệ source 512x512, hợp lệ.
        from medical.pipeline import DetectionFinding

        report_det = DetectionFinding(
            label="lesion", confidence=0.9,
            bbox=(215, 458, 392, 576),  # canvas 640-space
            bbox_reliable=True,
        )
        source_det = DetectionFinding(
            label="lesion", confidence=0.9,
            bbox=(151, 394, 328, 512),  # source 512-space, y2=512 chạm mép
            bbox_reliable=True,
        )
        payloads = MedicalImageAnalyzer._detection_payloads(
            report_detections=[report_det],
            source_frame_detections=[source_det],
            coordinate_frame="normalized_canvas",
            source_size=[512, 512],
            canvas_size=[640, 640],
        )
        self.assertEqual(len(payloads), 1)
        p = payloads[0]
        # bbox canvas (576 thuộc hệ canvas 640, hợp lệ)
        self.assertEqual(p["bbox"], [215, 458, 392, 576])
        self.assertEqual(p["bbox_image_size"], [640, 640])
        # bbox_source phải nằm trong 512x512, không vượt biên
        self.assertEqual(p["bbox_source"], [151, 394, 328, 512])
        self.assertEqual(p["bbox_source_image_size"], [512, 512])
        self.assertTrue(p["bbox_reliable"])
        self.assertEqual(p["coordinate_frame"], "normalized_canvas")

    def test_position_label_shows_image_size(self) -> None:
        # Test _position_label hiển thị kích thước ảnh cùng tọa độ
        from medical.reporting import _position_label

        # Có bbox_source với kích thước
        item = {
            "bbox_source": [75, 75, 150, 150],
            "bbox_source_image_size": [512, 512],
            "bbox_reliable": True,
        }
        label = _position_label(item)
        self.assertIn("75", label)
        self.assertIn("512x512", label)

        # Chỉ có bbox canvas với kích thước
        item = {
            "bbox": [100, 100, 200, 200],
            "bbox_image_size": [640, 640],
            "coordinate_frame": "normalized_canvas",
            "bbox_reliable": True,
        }
        label = _position_label(item)
        self.assertIn("100", label)
        self.assertIn("640x640", label)

        # Bbox không đáng tin
        item = {
            "bbox": [100, 100, 200, 200],
            "bbox_reliable": False,
        }
        label = _position_label(item)
        self.assertIn("không đáng tin", label)

    def test_analyze_image_rejects_color_non_medical_image_even_with_target(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "cat.jpg"
            arr = np.zeros((120, 120, 3), dtype=np.uint8)
            arr[:60, :, :] = [135, 206, 235]
            arr[60:, :, :] = [34, 139, 34]
            cv2.imwrite(str(image_path), arr)
            model_path = root / "model.pt"
            model_path.write_bytes(b"weights")
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=model_path,
                    working_dir=root / "work",
                    reports_dir=root / "reports",
                    processed_dir=root / "normalized",
                    overlay_dir=root / "overlay",
                    validation_min_confidence=0.70,
                )
            )
            with self.assertRaisesRegex(ValueError, "NON_MEDICAL_IMAGE"):
                analyzer.analyze_image(image_path, patient_code="BNCAT", target_key="brain")

    def test_analyze_image_rejects_coco_cat_even_if_grayscale_named_mri(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "brain_mri_cat.jpg"
            rng = np.random.default_rng(42)
            gray = rng.integers(30, 200, (128, 128), dtype=np.uint8)
            cv2.imwrite(str(image_path), np.stack([gray] * 3, axis=-1))
            model_path = root / "model.pt"
            model_path.write_bytes(b"weights")
            analyzer = MedicalImageAnalyzer(
                config=MedicalImageAnalyzerConfig(
                    model_path=model_path,
                    working_dir=root / "work",
                    reports_dir=root / "reports",
                    processed_dir=root / "normalized",
                    overlay_dir=root / "overlay",
                    validation_min_confidence=0.70,
                )
            )
            fake_coco = SimpleNamespace(
                predict=lambda *_a, **_kw: [
                    SimpleNamespace(
                        names={0: "cat"},
                        boxes=[SimpleNamespace(cls=[0], conf=[0.92])],
                    )
                ]
            )
            with patch("medical.validator._load_coco_guard_model", return_value=fake_coco):
                with self.assertRaisesRegex(ValueError, "NON_MEDICAL_IMAGE"):
                    analyzer.analyze_image(image_path, patient_code="BNCAT2", target_key="brain")

    def test_explicit_grayscale_selection_skips_coco_false_positive(self) -> None:
        """Chọn rõ target+modality xám thì không chặn vì COCO báo nhầm (clock trên MRI)."""
        from medical.validator import detect_non_medical_image

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "brain_mri.png"
            rng = np.random.default_rng(7)
            gray = rng.integers(30, 200, (128, 128), dtype=np.uint8)
            cv2.imwrite(str(path), np.stack([gray] * 3, axis=-1))
            fake_coco = SimpleNamespace(
                predict=lambda *_a, **_kw: [
                    SimpleNamespace(names={0: "clock"}, boxes=[SimpleNamespace(cls=[0], conf=[0.75])])
                ]
            )
            with patch("medical.validator._load_coco_guard_model", return_value=fake_coco):
                self.assertIsNone(
                    detect_non_medical_image(
                        path,
                        expected_modality="mri",
                        expected_target="brain",
                        explicit_medical_selection=True,
                    )
                )
                self.assertIsNotNone(
                    detect_non_medical_image(path, expected_modality="mri", expected_target="brain")
                )

    def test_mucosa_image_not_rejected_for_low_person_confidence(self) -> None:
        """Ảnh niêm mạc (nội soi) không bị chặn chỉ vì COCO đoán 'person' độ tin cậy thấp."""
        from medical.validator import detect_non_medical_image

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "endo.png"
            rng = np.random.default_rng(1)
            red = 150 + rng.integers(0, 60, (128, 128), dtype=np.uint8)
            green = 90 + rng.integers(0, 40, (128, 128), dtype=np.uint8)
            blue = 80 + rng.integers(0, 40, (128, 128), dtype=np.uint8)
            cv2.imwrite(str(path), np.stack([blue, green, red], axis=-1))
            fake_coco = SimpleNamespace(
                predict=lambda *_a, **_kw: [
                    SimpleNamespace(names={0: "person"}, boxes=[SimpleNamespace(cls=[0], conf=[0.70])])
                ]
            )
            with patch("medical.validator._load_coco_guard_model", return_value=fake_coco):
                self.assertIsNone(
                    detect_non_medical_image(path, expected_modality="endoscopy", expected_target="stomach")
                )

    def test_mucosa_image_rejected_for_confident_person(self) -> None:
        """Ảnh chụp người rõ ràng (conf cao) vẫn bị chặn kể cả khi tông giống niêm mạc."""
        from medical.validator import detect_non_medical_image

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "person.png"
            rng = np.random.default_rng(2)
            red = 160 + rng.integers(0, 50, (128, 128), dtype=np.uint8)
            green = 95 + rng.integers(0, 30, (128, 128), dtype=np.uint8)
            blue = 85 + rng.integers(0, 30, (128, 128), dtype=np.uint8)
            cv2.imwrite(str(path), np.stack([blue, green, red], axis=-1))
            fake_coco = SimpleNamespace(
                predict=lambda *_a, **_kw: [
                    SimpleNamespace(names={0: "person"}, boxes=[SimpleNamespace(cls=[0], conf=[0.95])])
                ]
            )
            with patch("medical.validator._load_coco_guard_model", return_value=fake_coco):
                reason = detect_non_medical_image(path, expected_modality="endoscopy", expected_target="stomach")
            self.assertIsNotNone(reason)
            self.assertIn("person", reason)

    def test_classify_findings_negative_labels_not_malignant(self) -> None:
        """Nhãn phủ định (no_tumor, normal, benign...) không bao giờ suspected_malignant."""
        analyzer = MedicalImageAnalyzer.__new__(MedicalImageAnalyzer)
        for label, conf in [
            ("no_tumor", 0.95), ("normal", 0.90), ("benign", 0.80), ("no_cancer", 0.99),
            ("kidney_normal", 0.95), ("normal_thyroid", 0.90), ("No", 0.92),
        ]:
            risk, malignant, _rec, _avg = analyzer._classify_findings(
                [DetectionFinding(label=label, confidence=conf, bbox=None)]
            )
            self.assertFalse(malignant, f"{label}@{conf} không được gắn ác tính")
            self.assertNotEqual(risk, "high_suspicion", f"{label}@{conf} không được high_suspicion")

    def test_classify_findings_abnormal_is_not_negative(self) -> None:
        """'abnormal' chứa chuỗi 'normal' nhưng không phải nhãn phủ định."""
        analyzer = MedicalImageAnalyzer.__new__(MedicalImageAnalyzer)
        risk, malignant, _rec, _avg = analyzer._classify_findings(
            [DetectionFinding(label="abnormal", confidence=0.9, bbox=None)]
        )
        self.assertEqual(risk, "high_suspicion")
        self.assertTrue(malignant)

    def test_classify_findings_nonfinite_confidence_is_uncertain(self) -> None:
        """Confidence NaN / ±inf trả về uncertain, không rơi vào nhánh ác tính và không sản xuất JSON-invalid."""
        analyzer = MedicalImageAnalyzer.__new__(MedicalImageAnalyzer)
        for conf in (float("nan"), float("inf"), float("-inf")):
            risk, malignant, _rec, avg = analyzer._classify_findings(
                [DetectionFinding(label="lesion", confidence=conf, bbox=None)]
            )
            self.assertEqual(risk, "uncertain")
            self.assertFalse(malignant)
            self.assertEqual(avg, 0.0)

    def test_classify_findings_actual_lesion_still_malignant(self) -> None:
        """Lesion thực sự ở confidence cao vẫn được cờ ác tính (không làm hỏng path hợp lệ)."""
        analyzer = MedicalImageAnalyzer.__new__(MedicalImageAnalyzer)
        risk, malignant, _rec, _avg = analyzer._classify_findings(
            [DetectionFinding(label="lesion", confidence=0.9, bbox=None)]
        )
        self.assertEqual(risk, "high_suspicion")
        self.assertTrue(malignant)

    def test_classify_findings_sorts_top_confidence_first(self) -> None:
        """Detection cao nhất phải được xét trước, không phụ thuộc thứ tự model trả về."""
        analyzer = MedicalImageAnalyzer.__new__(MedicalImageAnalyzer)
        risk, malignant, _rec, _avg = analyzer._classify_findings(
            [
                DetectionFinding(label="normal", confidence=0.2, bbox=None),
                DetectionFinding(label="glioma", confidence=0.9, bbox=None),
            ]
        )
        self.assertEqual(risk, "high_suspicion")
        self.assertTrue(malignant)

    def test_classify_findings_pneumonia_not_malignant(self) -> None:
        """Viêm phổi/COVID không phải ung thư: không được gắn cờ ác tính."""
        analyzer = MedicalImageAnalyzer.__new__(MedicalImageAnalyzer)
        for label in ("viral_pneumonia", "covid", "lung_opacity"):
            risk, malignant, _rec, _avg = analyzer._classify_findings(
                [DetectionFinding(label=label, confidence=0.9, bbox=None)]
            )
            self.assertFalse(malignant, label)
            self.assertNotEqual(risk, "high_suspicion", label)

    def test_active_target_key_reset_when_auto_detect_fails(self) -> None:
        """_active_target_key không được tái dùng của request trước khi auto-detect thất bại."""
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "input.jpg"
            cv2.imwrite(str(image_path), np.full((120, 160, 3), 200, dtype=np.uint8))

            config = MedicalImageAnalyzerConfig(
                model_path=root / "model.pt",
                working_dir=root / "work",
                reports_dir=root / "reports",
                processed_dir=root / "normalized",
                overlay_dir=root / "overlay",
                validation_min_confidence=0.10,
                demo_mode=True,
            )
            analyzer = MedicalImageAnalyzer(config=config)
            analyzer.validate_input = lambda _: ValidationResult(
                status="success", modality="ct", body_region=None, body_region_confidence=0.0
            )

            with patch("medical.pipeline.analyzer.infer_medical_upload_context", return_value=(None, None)):
                # Lần 1: target_key="breast" → _active_target_key = "breast"
                analyzer.analyze_image(image_path, patient_code="BN1", target_key="breast")
                self.assertEqual(analyzer._active_target_key, "breast")

                # Lần 2: target_key=None, auto-detect thất bại → _active_target_key phải về None
                analyzer.analyze_image(image_path, patient_code="BN2", target_key=None)
                self.assertIsNone(analyzer._active_target_key)

    def test_auto_detect_modality_resolves_specific_slot(self) -> None:
        """Modality cụ thể do classifier auto-detect phải thay pixel guess thô khi resolve slot."""
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "input.jpg"
            cv2.imwrite(str(image_path), np.full((120, 160, 3), 200, dtype=np.uint8))
            cancers = root / "cancers"
            (cancers / "cervical" / "colposcopy").mkdir(parents=True)
            (cancers / "cervical" / "colposcopy" / "classifier.pt").write_bytes(b"stub")

            config = MedicalImageAnalyzerConfig(
                model_path=root / "model.pt",
                working_dir=root / "work",
                reports_dir=root / "reports",
                processed_dir=root / "normalized",
                overlay_dir=root / "overlay",
                validation_min_confidence=0.10,
                target_model_root=cancers,
                demo_mode=True,
            )
            analyzer = MedicalImageAnalyzer(config=config)
            analyzer.validate_input = lambda _: ValidationResult(
                status="success", modality="Nội soi", body_region=None, body_region_confidence=0.0
            )

            with patch(
                "medical.pipeline.analyzer.infer_medical_upload_context",
                return_value=("cervical", "Ảnh soi cổ tử cung"),
            ):
                analyzer.analyze_image(image_path, patient_code="BN1", target_key=None)

            self.assertEqual(analyzer._active_target_key, "cervical")
            self.assertEqual(analyzer._active_modality, "Ảnh soi cổ tử cung")

    def test_retry_with_available_modality_when_slot_missing(self) -> None:
        """Modality nhận diện không có model thì phải thử modality khác của cùng target."""
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = MedicalImageAnalyzerConfig(
                model_path=root / "model.pt",
                working_dir=root / "work",
                reports_dir=root / "reports",
                processed_dir=root / "normalized",
                overlay_dir=root / "overlay",
                demo_mode=True,
            )
            analyzer = MedicalImageAnalyzer(config=config)
            analyzer._active_target_key = "brain"

            def fake_ensure_ready(target_key=None, modality=None):
                if modality == "CT sọ não":
                    raise FileNotFoundError("brain / CT sọ não chưa sẵn sàng")
                return root / "classifier.pt"

            analyzer.ensure_ready = fake_ensure_ready
            self.assertEqual(analyzer._retry_with_available_modality("CT sọ não"), "mri")
            self.assertIsNone(analyzer._retry_with_available_modality("MRI não"))

    def test_ensemble_cnn_failure_keeps_yolo_detections_unchanged(self) -> None:
        """Khi CNN predict lỗi, ensemble phải trả về detections YOLO gốc (không làm tụt confidence)."""
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "input.jpg"
            cv2.imwrite(str(image_path), np.full((120, 160, 3), 200, dtype=np.uint8))

            config = MedicalImageAnalyzerConfig(
                model_path=root / "model.pt",
                working_dir=root / "work",
                reports_dir=root / "reports",
                processed_dir=root / "normalized",
                overlay_dir=root / "overlay",
                validation_min_confidence=0.10,
                ensemble_yolo_weight=0.4,
                ensemble_cnn_weight=0.6,
                demo_mode=True,
            )
            analyzer = MedicalImageAnalyzer(config=config)

            yolo_dets = [
                DetectionFinding(label="lesion", confidence=0.80, bbox=(10, 10, 100, 100)),
                DetectionFinding(label="mass", confidence=0.75, bbox=(200, 200, 300, 300)),
            ]

            # CNN wrapper predict raise → ensemble phải trả về YOLO nguyên bản
            class _BadCnn:
                def predict(self, *a, **k):
                    raise RuntimeError("CNN dead")

            analyzer._load_cnn_wrapper = lambda: _BadCnn()
            image = cv2.imread(str(image_path))
            result = analyzer._ensemble_detections(image, yolo_dets)
            self.assertEqual(len(result), 2)
            self.assertEqual(result[0].label, "lesion")
            self.assertEqual(result[0].confidence, 0.80)
            self.assertEqual(result[1].label, "mass")
            self.assertEqual(result[1].confidence, 0.75)
