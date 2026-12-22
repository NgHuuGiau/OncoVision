from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from medical import prostate_provicnet_research as provicnet


class ProViCNetResearchTests(unittest.TestCase):
    def _write_inputs(self, root: Path, *, aligned: bool = True) -> dict[str, Path]:
        shape = (4, 8, 8)
        mask_array = np.zeros(shape, dtype=np.uint8)
        mask_array[:, 2:6, 2:6] = 1
        mask = sitk.GetImageFromArray(mask_array)
        mask.SetSpacing((0.7, 0.7, 3.0))
        mask_path = root / "gland.nii.gz"
        sitk.WriteImage(mask, str(mask_path))

        paths = {"gland_mask": mask_path}
        values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        for name in ("t2", "adc", "dwi"):
            image = sitk.GetImageFromArray(values + len(name))
            image.CopyInformation(mask)
            if name == "adc" and not aligned:
                image.SetSpacing((1.0, 1.0, 3.0))
            path = root / f"{name}.nii.gz"
            sitk.WriteImage(image, str(path))
            paths[name] = path
        return paths

    def _write_trus_inputs(self, root: Path) -> dict[str, Path]:
        shape = (4, 8, 8)
        mask_array = np.zeros(shape, dtype=np.uint8)
        mask_array[:, 2:6, 2:6] = 1
        mask = sitk.GetImageFromArray(mask_array)
        mask.SetSpacing((0.7, 0.7, 3.0))
        mask_path = root / "gland.nii.gz"
        sitk.WriteImage(mask, str(mask_path))
        image = sitk.GetImageFromArray(np.arange(np.prod(shape), dtype=np.float32).reshape(shape))
        image.CopyInformation(mask)
        image_path = root / "trus.nii.gz"
        sitk.WriteImage(image, str(image_path))
        return {"trus": image_path, "gland_mask": mask_path}

    def test_artifact_verification_checks_size_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            payload = b"verified checkpoint"
            checkpoint = root / "T2_best.pth"
            checkpoint.write_bytes(payload)
            expected_hash = hashlib.sha256(payload).hexdigest()
            with (
                patch.object(provicnet, "_VERIFIED_FILES", {}),
            ):
                provicnet._verify_artifact(checkpoint, len(payload), expected_hash)
                with self.assertRaisesRegex(ValueError, "Kích thước"):
                    provicnet._verify_artifact(checkpoint, len(payload) + 1, expected_hash)

    def test_dinov2_hub_wrapper_rejects_cache_miss_without_network_access(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(torch.hub, "get_dir", return_value=temp_dir):
                with provicnet._offline_dinov2_hub():
                    with self.assertRaisesRegex(RuntimeError, "không tự tải source"):
                        torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg")

    def test_mri_validator_requires_aligned_sequences_and_gland_mask(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = self._write_inputs(Path(temp_dir))
            provicnet.validate_provicnet_mri_inputs(paths)

            paths = self._write_inputs(Path(temp_dir), aligned=False)
            with self.assertRaisesRegex(ValueError, "cùng kích thước"):
                provicnet.validate_provicnet_mri_inputs(paths)

    def test_predict_writes_resized_research_mask_with_original_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._write_inputs(root)
            output_path = root / "mask.nii.gz"
            prediction = np.zeros((6, 448, 448), dtype=np.uint8)
            prediction[:, 200:240, 200:240] = 2

            def runner(modality, received_paths, cancer_mask_path):
                self.assertEqual(modality, "mri")
                self.assertEqual(received_paths, paths)
                self.assertTrue(cancer_mask_path.is_file())
                empty_mask = sitk.GetArrayFromImage(sitk.ReadImage(str(cancer_mask_path)))
                self.assertEqual(int(empty_mask.sum()), 0)
                return prediction

            with patch.object(provicnet, "ensure_provicnet_artifacts", return_value={}):
                result = provicnet.predict_provicnet("mri", paths, output_path, runner=runner)

            self.assertTrue(output_path.is_file())
            self.assertTrue(result.research_only)
            self.assertFalse(result.clinical_validation)
            self.assertGreater(result.voxel_counts["cancer"], 0)
            output = sitk.ReadImage(str(output_path))
            self.assertEqual(output.GetSize(), sitk.ReadImage(str(paths["t2"])).GetSize())
            self.assertEqual(output.GetSpacing(), sitk.ReadImage(str(paths["t2"])).GetSpacing())
            self.assertFalse((root / "empty_cancer_reference.nii.gz").exists())

    def test_predict_rejects_bad_modality_without_loading_artifacts(self) -> None:
        with patch.object(provicnet, "ensure_provicnet_artifacts") as ensure_artifacts:
            with self.assertRaisesRegex(ValueError, "mri.*trus"):
                provicnet.predict_provicnet("xray", {}, "mask.nii.gz")
        ensure_artifacts.assert_not_called()

    def test_trus_validator_and_predict_write_research_mask(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._write_trus_inputs(root)
            provicnet.validate_provicnet_trus_inputs(paths)
            output_path = root / "trus_mask.nii.gz"
            prediction = np.ones((12, 448, 448), dtype=np.uint8)

            with patch.object(provicnet, "ensure_provicnet_artifacts", return_value={}):
                result = provicnet.predict_provicnet(
                    "trus",
                    paths,
                    output_path,
                    runner=lambda modality, inputs, cancer_mask: prediction,
                )

            self.assertEqual(result.modality, "trus")
            self.assertTrue(result.output_path.is_file())
            self.assertGreater(result.voxel_counts["prostate_gland"], 0)
            self.assertEqual(sitk.ReadImage(str(output_path)).GetSize(), sitk.ReadImage(str(paths["trus"])).GetSize())


if __name__ == "__main__":
    unittest.main()