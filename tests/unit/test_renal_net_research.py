from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from medical import renal_net_research


class RenalNetResearchTests(unittest.TestCase):
    def test_missing_artifacts_fail_without_creating_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_root = root / "model"
            payload = b"research-checkpoint-bytes"
            model_files = {"checkpoint.pth": ("checkpoint.pth", len(payload), hashlib.sha256(payload).hexdigest())}

            with patch.object(renal_net_research, "MODEL_ROOT", model_root), patch.object(
                renal_net_research, "MODEL_FILES", model_files
            ):
                with self.assertRaisesRegex(FileNotFoundError, "không giải nén/tải model"):
                    renal_net_research.ensure_renal_net_model()

            self.assertFalse(model_root.exists())

    def test_existing_local_artifact_is_verified_without_modification(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_root = root / "model"
            model_root.mkdir()
            payload = b"local model artifact"
            checkpoint = model_root / "checkpoint.pth"
            checkpoint.write_bytes(payload)
            model_files = {"checkpoint.pth": ("checkpoint.pth", len(payload), hashlib.sha256(payload).hexdigest())}

            with patch.object(renal_net_research, "MODEL_ROOT", model_root), patch.object(
                renal_net_research, "MODEL_FILES", model_files
            ):
                result = renal_net_research.ensure_renal_net_model()

            self.assertEqual(result, model_root)
            self.assertEqual(checkpoint.read_bytes(), payload)

    def test_hash_mismatch_fails_without_overwriting_local_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_root = root / "model"
            model_root.mkdir()
            checkpoint = model_root / "checkpoint.pth"
            checkpoint.write_bytes(b"not-the-expected-checkpoint")
            original_bytes = checkpoint.read_bytes()
            model_files = {"checkpoint.pth": ("checkpoint.pth", len(original_bytes), "0" * 64)}

            with patch.object(renal_net_research, "MODEL_ROOT", model_root), patch.object(
                renal_net_research, "MODEL_FILES", model_files
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    renal_net_research.ensure_renal_net_model()

            self.assertEqual(checkpoint.read_bytes(), original_bytes)

    def test_predict_runs_upstream_runner_and_summarizes_segmentation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "input.nii.gz"
            output_path = root / "mask.nii.gz"
            sitk.WriteImage(sitk.GetImageFromArray(np.zeros((3, 4, 5), dtype=np.float32)), str(input_path))
            mask = np.zeros((3, 4, 5), dtype=np.uint8)
            mask[0, 0, 0] = 1
            mask[1, 1, 1] = 2
            output_image = sitk.GetImageFromArray(mask)
            output_image.SetSpacing((2.0, 2.0, 2.0))

            def runner(images, **kwargs):
                self.assertEqual(images, [input_path])
                self.assertEqual(kwargs["model_path"], root / "models")
                self.assertEqual(kwargs["output_path"], output_path)
                self.assertFalse(kwargs["crop_roi"])
                self.assertTrue(kwargs["mri"])
                sitk.WriteImage(output_image, str(output_path))
                return 0

            with patch.object(renal_net_research, "ensure_renal_net_model", return_value=root / "models"):
                result = renal_net_research.predict_renal_net_mri(
                    input_path,
                    output_path,
                    sequence="T2",
                    runner=runner,
                )

            self.assertEqual(result.sequence, "T2")
            self.assertEqual(result.kidney_voxels, 1)
            self.assertEqual(result.renal_mass_voxels, 1)
            self.assertAlmostEqual(result.renal_mass_volume_ml, 0.008)
            self.assertTrue(result.research_only)
            self.assertFalse(result.clinical_validation)

    def test_rejects_unsupported_sequence_before_loading_model(self) -> None:
        with patch.object(renal_net_research, "ensure_renal_net_model") as ensure_model:
            with self.assertRaisesRegex(ValueError, "T1 hoặc T2"):
                renal_net_research.predict_renal_net_mri("input.nii.gz", "mask.nii.gz", sequence="CT")
        ensure_model.assert_not_called()

    def test_volume_validator_requires_single_scalar_3d_image(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            volume_path = Path(temp_dir) / "slice.nii.gz"
            sitk.WriteImage(sitk.GetImageFromArray(np.zeros((4, 5), dtype=np.float32)), str(volume_path))
            with self.assertRaisesRegex(ValueError, "3D"):
                renal_net_research.validate_renal_net_mri_volume(volume_path)


if __name__ == "__main__":
    unittest.main()