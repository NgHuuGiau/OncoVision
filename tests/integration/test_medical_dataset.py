from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import nibabel as nib
import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.filewriter import dcmwrite

from medical.dataset import (
    _guess_cancer_by_classifiers,
    infer_medical_upload_context,
    is_medical_volume_source,
    is_supported_medical_upload_path,
    load_medical_volume_slices,
    normalize_uploaded_image,
    resolve_medical_upload_path,
    sample_medical_video_frames,
)


class MedicalDatasetTests(unittest.TestCase):
    def test_auto_detect_does_not_load_unadmitted_classifier(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "scan.png"
            source.touch()
            classifier = root / "liver" / "ct" / "classifier.pt"
            classifier.parent.mkdir(parents=True)
            classifier.write_bytes(b"unadmitted checkpoint")

            with (
                patch("medical.cancer_model_registry.CANCERS_DIR", root),
                patch(
                    "medical.cancer_model_registry.catalogued_model_entry",
                    return_value=None,
                ),
                patch("medical.cancer_model_registry.probe_runtime_capability") as probe,
                patch("medical.cnn_classifier.load_cnn_classifier") as load_classifier,
                patch(
                    "medical.dataset._extract_pixel_features",
                    return_value={
                        "mean": 120.0,
                        "std": 30.0,
                        "channel_diff": 0.0,
                        "black_ratio": 0.2,
                        "local_var": 100.0,
                    },
                ),
                patch("medical.dataset.guess_modality_from_pixels", return_value="CT"),
            ):
                result = _guess_cancer_by_classifiers(source)

            self.assertEqual(result, (None, None))
            probe.assert_not_called()
            load_classifier.assert_not_called()

    def test_auto_detect_probes_admitted_classifier_before_prediction(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "scan.png"
            source.touch()
            classifier = root / "liver" / "ct" / "classifier.pt"
            classifier.parent.mkdir(parents=True)
            classifier.write_bytes(b"admitted checkpoint")
            wrapper = Mock()
            wrapper.predict.return_value = [
                {
                    "confidence": 0.95,
                    "label": "malignant",
                    "probabilities": {"normal": 0.05, "malignant": 0.95},
                }
            ]

            with (
                patch("medical.cancer_model_registry.CANCERS_DIR", root),
                patch(
                    "medical.cancer_model_registry.catalogued_model_entry",
                    return_value={"labels": ["normal", "malignant"]},
                ) as catalog_entry,
                patch(
                    "medical.cancer_model_registry.probe_runtime_capability",
                    return_value=(True, ""),
                ) as probe,
                patch(
                    "medical.cnn_classifier.load_cnn_classifier",
                    return_value=wrapper,
                ) as load_classifier,
                patch(
                    "medical.dataset._extract_pixel_features",
                    return_value={
                        "mean": 120.0,
                        "std": 30.0,
                        "channel_diff": 0.0,
                        "black_ratio": 0.2,
                        "local_var": 100.0,
                    },
                ),
                patch("medical.dataset.guess_modality_from_pixels", return_value="CT"),
            ):
                result = _guess_cancer_by_classifiers(source)

            self.assertEqual(result, ("liver", "CT gan"))
            catalog_entry.assert_called_once_with(
                classifier,
                "liver",
                "classifier",
                "ct",
                base=root,
            )
            probe.assert_called_once_with(
                classifier,
                "classifier",
                expected_labels=["normal", "malignant"],
            )
            load_classifier.assert_called_once_with(classifier, use_cache=True)
            wrapper.predict.assert_called_once_with(str(source), top_k=5)

    def test_video_sampler_spreads_frames_across_video(self) -> None:
        class FakeCapture:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return 10 if prop in {cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FPS} else 0

            def set(self, _prop, value):
                self.index = int(value)

            def read(self):
                return True, np.full((8, 8, 3), self.index, dtype=np.uint8)

            def release(self):
                return None

        with patch("medical.dataset.cv2.VideoCapture", return_value=FakeCapture()):
            frames = sample_medical_video_frames("case.mp4", max_frames=3)
        self.assertEqual([item[0] for item in frames], [0, 4, 9])
        self.assertEqual(frames[-1][1], 0.9)

    def test_normalize_uploaded_image_letterboxes_to_square_rgb(self) -> None:
        with TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "input.png"
            Image.new("L", (300, 100), color=180).save(source)

            normalized = normalize_uploaded_image(source, Path(temp_dir) / "out", image_size=256)

            self.assertTrue(normalized.exists())
            with Image.open(normalized) as image:
                self.assertEqual(image.size, (256, 256))
                self.assertEqual(image.mode, "RGB")

    def test_normalize_uploaded_image_uses_unique_filenames(self) -> None:
        with TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "input.png"
            Image.new("RGB", (64, 64), color=(10, 20, 30)).save(source)

            first = normalize_uploaded_image(source, Path(temp_dir) / "out", image_size=128)
            second = normalize_uploaded_image(source, Path(temp_dir) / "out", image_size=128)

            self.assertNotEqual(first.name, second.name)

    def test_normalize_uploaded_image_handles_alpha_and_extension_support(self) -> None:
        with TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "input.tiff"
            Image.new("RGBA", (100, 50), color=(255, 0, 0, 128)).save(source)

            normalized = normalize_uploaded_image(source, Path(temp_dir) / "out", image_size=128)

            self.assertTrue(is_supported_medical_upload_path(source))
            with Image.open(normalized) as image:
                self.assertEqual(image.size, (128, 128))
                self.assertEqual(image.mode, "RGB")

    def test_normalize_uploaded_image_accepts_dicom(self) -> None:
        with TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "input.dcm"
            file_meta = FileMetaDataset()
            file_meta.MediaStorageSOPClassUID = pydicom.uid.generate_uid()
            file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
            file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
            file_meta.ImplementationClassUID = pydicom.uid.generate_uid()

            dataset = FileDataset(str(source), {}, file_meta=file_meta, preamble=b"\0" * 128)
            dataset.Rows = 32
            dataset.Columns = 16
            dataset.SamplesPerPixel = 1
            dataset.PhotometricInterpretation = "MONOCHROME2"
            dataset.BitsAllocated = 16
            dataset.BitsStored = 16
            dataset.HighBit = 15
            dataset.PixelRepresentation = 0
            dataset.PixelData = (np.arange(32 * 16, dtype=np.uint16).reshape(32, 16)).tobytes()
            dcmwrite(source, dataset, little_endian=True, implicit_vr=False)

            normalized = normalize_uploaded_image(source, Path(temp_dir) / "out", image_size=96)

            self.assertTrue(is_supported_medical_upload_path(source))
            with Image.open(normalized) as image:
                self.assertEqual(image.size, (96, 96))
                self.assertEqual(image.mode, "RGB")

    def test_resolve_medical_upload_path_picks_middle_dicom_slice_from_folder(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "series"
            root.mkdir()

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
                dataset.PixelData = (np.full((16, 16), value, dtype=np.uint16)).tobytes()
                dcmwrite(path, dataset, little_endian=True, implicit_vr=False)

            first = root / "slice_001.dcm"
            middle = root / "slice_002.dcm"
            last = root / "slice_003.dcm"
            make_dicom(first, 10)
            make_dicom(middle, 20)
            make_dicom(last, 30)

            resolved = resolve_medical_upload_path(root)

            self.assertEqual(resolved.name, "slice_002.dcm")
            self.assertTrue(is_supported_medical_upload_path(root))

    def test_normalize_uploaded_image_accepts_dicom_series_folder(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "series"
            root.mkdir()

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
                dataset.PixelData = np.full((16, 16), value, dtype=np.uint16).tobytes()
                dcmwrite(path, dataset, little_endian=True, implicit_vr=False)

            make_dicom(root / "slice_001.dcm", 10)
            make_dicom(root / "slice_002.dcm", 20)
            make_dicom(root / "slice_003.dcm", 30)

            normalized = normalize_uploaded_image(root, Path(temp_dir) / "out", image_size=128)

            self.assertTrue(is_supported_medical_upload_path(root))
            with Image.open(normalized) as image:
                self.assertEqual(image.size, (128, 128))
                self.assertEqual(image.mode, "RGB")
            self.assertEqual(len(load_medical_volume_slices(root)), 3)
            self.assertTrue(is_medical_volume_source(root))

    def test_infer_medical_upload_context_uses_dicom_metadata(self) -> None:
        with TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "chest_ct_series.dcm"
            file_meta = FileMetaDataset()
            file_meta.MediaStorageSOPClassUID = pydicom.uid.generate_uid()
            file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
            file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
            file_meta.ImplementationClassUID = pydicom.uid.generate_uid()

            dataset = FileDataset(str(source), {}, file_meta=file_meta, preamble=b"\0" * 128)
            dataset.Modality = "CT"
            dataset.SeriesDescription = "Chest CT lung screening"
            dataset.BodyPartExamined = "CHEST"
            dataset.Rows = 16
            dataset.Columns = 16
            dataset.SamplesPerPixel = 1
            dataset.PhotometricInterpretation = "MONOCHROME2"
            dataset.BitsAllocated = 16
            dataset.BitsStored = 16
            dataset.HighBit = 15
            dataset.PixelRepresentation = 0
            dataset.PixelData = np.full((16, 16), 20, dtype=np.uint16).tobytes()
            dcmwrite(source, dataset, little_endian=True, implicit_vr=False)

            target_key, modality = infer_medical_upload_context(source)

            self.assertEqual(target_key, "lung")
            self.assertEqual(modality, "CT ngực")

    def test_infer_medical_upload_context_recognizes_new_cancer_targets(self) -> None:
        cases = (
            ("kidney_ct_scan.jpg", "kidney", "CT thận"),
            ("pancreatic_mri_scan.jpg", "pancreas", "MRI tụy"),
            ("thyroid_ultrasound_scan.jpg", "thyroid", "Siêu âm tuyến giáp"),
        )
        with TemporaryDirectory() as temp_dir:
            for filename, expected_target, expected_modality in cases:
                path = Path(temp_dir) / filename
                path.touch()
                self.assertEqual(infer_medical_upload_context(path), (expected_target, expected_modality))

    def test_normalize_uploaded_image_accepts_nifti_volume(self) -> None:
        with TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "volume.nii.gz"
            volume = np.zeros((24, 18, 5), dtype=np.float32)
            volume[:, :, 0] = 5
            volume[:, :, 2] = 50
            volume[:, :, 4] = 100
            nib.save(nib.Nifti1Image(volume, affine=np.eye(4)), source)

            normalized = normalize_uploaded_image(source, Path(temp_dir) / "out", image_size=128)

            self.assertTrue(is_supported_medical_upload_path(source))
            with Image.open(normalized) as image:
                self.assertEqual(image.size, (128, 128))
                self.assertEqual(image.mode, "RGB")
            self.assertEqual(len(load_medical_volume_slices(source)), 5)
            self.assertTrue(is_medical_volume_source(source))
