"""Research-only inference for the quarantined Renal-Net MRI segmentation model."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.chat_ui.paths import PROJECT_ROOT

MODEL_ROOT = PROJECT_ROOT / "models" / "backup" / "shared_quarantine" / "kidney-renalnet-mri"
MODEL_CHECKPOINT_RELATIVE_PATH = Path(
    "nnUnet_results/Dataset103_KidneyMRI/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/fold_all/checkpoint_best.pth"
)
MODEL_CHECKPOINT_SHA256 = "04855d0f8057a8dbbbe4c06883ca281e154802a76e0a3c93918900beaf72da87"
MODEL_FILES = {
    "nnUnet_results/Dataset103_KidneyMRI/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/dataset.json": (
        "nnUnet_results/Dataset103_KidneyMRI/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/dataset.json",
        194,
        "f85b2e1f35b2e6dd7e2bf10d74918f60fe4184b4b5f695c85e30c4d58358469d",
    ),
    "nnUnet_results/Dataset103_KidneyMRI/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/plans.json": (
        "nnUnet_results/Dataset103_KidneyMRI/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/plans.json",
        10829,
        "bbf961735b18e05b9edef0a05f7529aad951f5bd43db9463dfafa19b240aff9f",
    ),
    MODEL_CHECKPOINT_RELATIVE_PATH.as_posix(): (
        MODEL_CHECKPOINT_RELATIVE_PATH.as_posix(),
        819_540_581,
        MODEL_CHECKPOINT_SHA256,
    ),
}
SEQUENCE_LABELS = {"t1": "T1", "t2": "T2"}
RESEARCH_DISCLAIMER = (
    "Chỉ phục vụ nghiên cứu: Renal-Net phân đoạn thận và khối bất thường trên MRI; "
    "nhãn khối bất thường có thể gồm nang hoặc khối u, không xác định lành/ác và "
    "không phải chẩn đoán ung thư đã được xác minh tại OncoVision."
)
_VERIFIED_FILES: dict[tuple[str, int, int], str] = {}


@dataclass(frozen=True)
class RenalNetResearchResult:
    sequence: str
    kidney_voxels: int
    renal_mass_voxels: int
    renal_mass_volume_ml: float
    research_only: bool = True
    clinical_validation: bool = False
    disclaimer: str = RESEARCH_DISCLAIMER


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_artifact(path: Path, expected_size: int, expected_sha256: str) -> None:
    try:
        stat = path.stat()
    except OSError as exc:
        raise FileNotFoundError(f"Thiếu artifact Renal-Net: {path}") from exc
    if stat.st_size != expected_size:
        raise ValueError(f"Kích thước artifact Renal-Net không khớp: {path}")
    cache_key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    actual_sha256 = _VERIFIED_FILES.get(cache_key)
    if actual_sha256 is None:
        actual_sha256 = sha256_file(path)
        _VERIFIED_FILES[cache_key] = actual_sha256
    if actual_sha256 != expected_sha256:
        raise ValueError(f"SHA-256 artifact Renal-Net không khớp: {path}")


def ensure_renal_net_model() -> Path:
    """Verify pre-provisioned local artifacts without extracting or writing files."""
    missing = []
    for relative_path, expected_size, expected_sha256 in MODEL_FILES.values():
        artifact = MODEL_ROOT / relative_path
        if artifact.is_file():
            _verify_artifact(artifact, expected_size, expected_sha256)
        else:
            missing.append(artifact)
    if missing:
        missing_paths = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            "Thiếu artifact Renal-Net đã được chủ dự án cung cấp: "
            f"{missing_paths}. Runtime chỉ đọc file có sẵn và không giải nén/tải model."
        )
    return MODEL_ROOT


def _summarize_mask(mask_path: Path, sequence: str) -> RenalNetResearchResult:
    try:
        import SimpleITK as sitk
    except ImportError as exc:  # pragma: no cover - SimpleITK is a base dependency
        raise RuntimeError("Thiếu SimpleITK để đọc mask Renal-Net.") from exc

    image = sitk.ReadImage(str(mask_path))
    labels = np.asarray(sitk.GetArrayFromImage(image))
    if labels.ndim != 3 or not set(np.unique(labels).tolist()).issubset({0, 1, 2}):
        raise RuntimeError("Renal-Net trả mask không đúng 3 nhãn đã xác minh.")
    kidney_voxels = int(np.count_nonzero(labels == 1))
    renal_mass_voxels = int(np.count_nonzero(labels == 2))
    voxel_volume_ml = float(np.prod(image.GetSpacing())) / 1000.0
    return RenalNetResearchResult(
        sequence=SEQUENCE_LABELS[sequence],
        kidney_voxels=kidney_voxels,
        renal_mass_voxels=renal_mass_voxels,
        renal_mass_volume_ml=renal_mass_voxels * voxel_volume_ml,
    )


def validate_renal_net_mri_volume(path: str | Path, *, max_voxels: int = 64_000_000) -> None:
    """Check medical-image metadata without loading the complete volume into memory."""
    try:
        import SimpleITK as sitk
    except ImportError as exc:  # pragma: no cover - SimpleITK is a base dependency
        raise RuntimeError("Thiếu SimpleITK để kiểm tra volume MRI.") from exc

    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    size = tuple(int(value) for value in reader.GetSize())
    spacing = tuple(float(value) for value in reader.GetSpacing())
    if reader.GetDimension() != 3 or len(size) != 3 or reader.GetNumberOfComponents() != 1:
        raise ValueError("Renal-Net chỉ nhận một volume MRI vô hướng 3D.")
    if any(value <= 0 for value in size) or int(np.prod(size, dtype=np.int64)) > max_voxels:
        raise ValueError("Volume MRI rỗng hoặc vượt giới hạn 64 triệu voxel.")
    if any(not np.isfinite(value) or value <= 0 for value in spacing):
        raise ValueError("Spacing vật lý của volume MRI không hợp lệ.")


def predict_renal_net_mri(
    input_path: str | Path,
    output_path: str | Path,
    *,
    sequence: str,
    runner: Callable[..., Any] | None = None,
) -> RenalNetResearchResult:
    """Run the upstream MRI pipeline on one declared T1 or T2 volume."""
    normalized_sequence = sequence.strip().lower()
    if normalized_sequence not in SEQUENCE_LABELS:
        raise ValueError("Renal-Net MRI chỉ nhận chuỗi T1 hoặc T2.")
    model_root = ensure_renal_net_model()
    if runner is None:
        try:
            from kidney_abnormality_segmentation.inference import run as default_runner
        except ImportError as exc:
            raise RuntimeError(
                "Thiếu package Renal-Net; cài extra bằng `uv sync --extra renal-net-research`."
            ) from exc
        runner = default_runner
    assert runner is not None

    source = Path(input_path)
    destination = Path(output_path)
    return_code = runner(
        [source],
        model_path=model_root,
        output_path=destination,
        crop_roi=False,
        run_fast=False,
        mri=True,
    )
    if return_code not in (None, 0):
        raise RuntimeError(f"Pipeline Renal-Net kết thúc với mã {return_code}.")
    if not destination.is_file():
        raise RuntimeError("Pipeline Renal-Net không tạo được mask đầu ra.")
    return _summarize_mask(destination, normalized_sequence)