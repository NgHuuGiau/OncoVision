"""Research-only inference adapter for the quarantined ProViCNet checkpoints."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

import numpy as np

from app.chat_ui.paths import PROJECT_ROOT

MODEL_ROOT = PROJECT_ROOT / "models" / "pretrained" / "_quarantine" / "prostate-provicnet"
SOURCE_ROOT = Path(os.environ.get("ONCOVISION_PROVICNET_SOURCE", MODEL_ROOT / "source"))
SOURCE_COMMIT = "1b016ac90e4eb57f34114b33914f21ff079894f9"
MODEL_FILES = {
    "T2_best.pth": (179_832_263, "8433944d3ed684f90da064625d3fadf7f2501c17c94b9b9376206bff3b1078bb"),
    "ADC_best.pth": (179_832_469, "13b99e9e0e3b38d5fec6f1350d670bcc30d9b7d9d6a6b40975b7ac21fddb0059"),
    "DWI_best.pth": (179_832_469, "7ba99717cb635b6af2488971756948cc3f9ab9e087c505b1dc15ac178292a75f"),
    "mpMRI_Fusion_best.pth": (7_119_499, "7a361e1111f38958788f5e7a58000cdd759d8a7154ff02dd71b65f56d1b981b0"),
    "TRUS_best.pth": (179_810_165, "e4b54c558350824ff8cee5f5c279392580420df1676bf0286e4c90b01b8467f4"),
}
MRI_FILES = ("T2_best.pth", "ADC_best.pth", "DWI_best.pth", "mpMRI_Fusion_best.pth")
TRUS_FILES = ("TRUS_best.pth",)
CLASS_LABELS = ("background", "prostate_gland", "cancer")
RESEARCH_DISCLAIMER = (
    "Chỉ phục vụ nghiên cứu. Đây là phân vùng MRI/TRUS theo checkpoint upstream, "
    "chưa được kiểm định trên dữ liệu OncoVision và không phải chẩn đoán lâm sàng."
)
MAX_VOLUME_VOXELS = 32_000_000
_VERIFIED_FILES: dict[tuple[str, int, int], str] = {}
_MODEL_CACHE: dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()
_UPSTREAM_MODULES: dict[str, Any] | None = None


@dataclass(frozen=True)
class ProViCNetResearchResult:
    modality: str
    output_path: Path
    voxel_counts: dict[str, int]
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
        raise FileNotFoundError(f"Thiếu checkpoint ProViCNet đã tải sẵn: {path.name}") from exc
    if stat.st_size != expected_size:
        raise ValueError(f"Kích thước checkpoint ProViCNet không khớp: {path.name}")
    cache_key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    actual_sha256 = _VERIFIED_FILES.get(cache_key)
    if actual_sha256 is None:
        actual_sha256 = sha256_file(path)
        _VERIFIED_FILES[cache_key] = actual_sha256
    if actual_sha256 != expected_sha256:
        raise ValueError(f"SHA-256 checkpoint ProViCNet không khớp: {path.name}")


def ensure_provicnet_artifacts(modality: str) -> dict[str, Path]:
    normalized = modality.strip().lower()
    required: tuple[str, ...]
    if normalized == "mri":
        required = MRI_FILES
    elif normalized == "trus":
        required = TRUS_FILES
    else:
        raise ValueError("ProViCNet chỉ hỗ trợ modality `mri` hoặc `trus`.")

    paths: dict[str, Path] = {}
    for name in required:
        expected_size, expected_sha256 = MODEL_FILES[name]
        path = MODEL_ROOT / name
        _verify_artifact(path, expected_size, expected_sha256)
        paths[name] = path
    return paths


def _volume_info(path: Path, *, max_voxels: int) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    try:
        import SimpleITK as sitk
    except ImportError as exc:  # pragma: no cover - SimpleITK is a base dependency
        raise RuntimeError("Thiếu SimpleITK để đọc volume ProViCNet.") from exc

    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    size = tuple(int(value) for value in reader.GetSize())
    spacing = tuple(float(value) for value in reader.GetSpacing())
    origin = tuple(float(value) for value in reader.GetOrigin())
    direction = tuple(float(value) for value in reader.GetDirection())
    if reader.GetDimension() != 3 or len(size) != 3 or reader.GetNumberOfComponents() != 1:
        raise ValueError("ProViCNet chỉ nhận volume NIfTI vô hướng 3D.")
    if any(value <= 0 for value in size) or int(np.prod(size, dtype=np.int64)) > max_voxels:
        raise ValueError("Volume ProViCNet rỗng hoặc vượt giới hạn voxel.")
    if any(not np.isfinite(value) or value <= 0 for value in spacing):
        raise ValueError("Spacing vật lý của volume ProViCNet không hợp lệ.")
    if any(not np.isfinite(value) for value in (*origin, *direction)):
        raise ValueError("Origin/direction của volume ProViCNet không hợp lệ.")
    return size, spacing, origin, direction


def _validate_aligned_inputs(paths: Mapping[str, Path], image_names: tuple[str, ...], *, max_voxels: int) -> None:
    reference_name = image_names[0]
    reference = _volume_info(paths[reference_name], max_voxels=max_voxels)
    for name in (*image_names[1:], "gland_mask"):
        current = _volume_info(paths[name], max_voxels=max_voxels)
        if current[0] != reference[0] or not all(
            np.allclose(reference[index], current[index], rtol=0, atol=1e-4) for index in (1, 2, 3)
        ):
            raise ValueError("Các chuỗi ảnh và gland mask phải cùng kích thước, spacing, origin và direction.")

    import SimpleITK as sitk

    mask_image = sitk.ReadImage(str(paths["gland_mask"]))
    mask = sitk.GetArrayViewFromImage(mask_image)
    if not np.isfinite(mask).all() or not np.isin(np.unique(mask), (0, 1)).all() or not np.any(mask == 1):
        raise ValueError("Gland mask phải là mask nhị phân 0/1 và chứa vùng tuyến tiền liệt.")
    for name in image_names:
        image = sitk.ReadImage(str(paths[name]))
        values = sitk.GetArrayViewFromImage(image)
        if not np.isfinite(values).all():
            raise ValueError(f"Volume {name} có giá trị NaN hoặc vô hạn.")
        roi_values = values[mask == 1]
        if roi_values.size == 0 or float(np.std(roi_values)) <= 1e-8:
            raise ValueError(f"Volume {name} không có cường độ biến thiên trong gland mask.")


def validate_provicnet_mri_inputs(paths: Mapping[str, Path], *, max_voxels: int = MAX_VOLUME_VOXELS) -> None:
    required = {"t2", "adc", "dwi", "gland_mask"}
    if set(paths) != required:
        raise ValueError("mpMRI cần đúng bốn volume: T2, ADC, DWI và gland mask.")
    _validate_aligned_inputs(paths, ("t2", "adc", "dwi"), max_voxels=max_voxels)


def validate_provicnet_trus_inputs(paths: Mapping[str, Path], *, max_voxels: int = MAX_VOLUME_VOXELS) -> None:
    required = {"trus", "gland_mask"}
    if set(paths) != required:
        raise ValueError("TRUS cần volume ảnh và gland mask.")
    _validate_aligned_inputs(paths, ("trus",), max_voxels=max_voxels)


def _source_checkout() -> Path:
    source = SOURCE_ROOT.resolve()
    if not (source / "inference_mpMRI.py").is_file() or not (source / "inference_TRUS.py").is_file():
        raise FileNotFoundError(
            "Thiếu source ProViCNet. Cần checkout upstream đúng revision và đặt tại "
            f"{source} hoặc cấu hình ONCOVISION_PROVICNET_SOURCE."
        )
    try:
        revision = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(source), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Không xác minh được source checkout ProViCNet.") from exc
    if revision != SOURCE_COMMIT or dirty:
        raise RuntimeError("Source ProViCNet phải đúng revision đã ghim và không có thay đổi cục bộ.")
    return source


@contextmanager
def _offline_dinov2_hub():
    """Require DINOv2 code and weights to exist in Torch Hub cache; never fetch them here."""
    import torch

    hub = torch.hub
    original_load = hub.load
    original_load_state_dict = hub.load_state_dict_from_url
    hub_root = Path(hub.get_dir())
    dinov2_repo = hub_root / "facebookresearch_dinov2_main"

    def load_cached(repo_or_dir: str, model: str, *args: Any, **kwargs: Any) -> Any:
        if repo_or_dir != "facebookresearch/dinov2" or not (dinov2_repo / "hubconf.py").is_file():
            raise RuntimeError("DINOv2 source chưa có trong cache Torch Hub; ứng dụng không tự tải source.")
        kwargs.pop("source", None)
        return original_load(str(dinov2_repo), model, *args, source="local", **kwargs)

    def load_state_dict_cached(url: str, *args: Any, **kwargs: Any) -> Any:
        model_dir = kwargs.get("model_dir")
        if model_dir is None and args:
            model_dir = args[0]
        cache_dir = Path(model_dir) if model_dir is not None else hub_root / "checkpoints"
        filename = kwargs.get("file_name") or Path(urlparse(url).path).name
        if not (cache_dir / filename).is_file():
            raise RuntimeError("DINOv2 weights chưa có trong cache Torch Hub; ứng dụng không tự tải weights.")
        return original_load_state_dict(url, *args, **kwargs)

    hub.load = load_cached
    hub.load_state_dict_from_url = load_state_dict_cached
    try:
        yield
    finally:
        hub.load = original_load
        hub.load_state_dict_from_url = original_load_state_dict


def _load_upstream_modules() -> dict[str, Any]:
    global _UPSTREAM_MODULES
    if _UPSTREAM_MODULES is not None:
        return _UPSTREAM_MODULES
    source = _source_checkout()
    source_text = str(source)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    try:
        from ProViCNet.ModelArchitectures.Models import GetModel
        from ProViCNet.ModelArchitectures.ProViCNet.ProViCNet import (
            FusionModalities,
            load_partial_weights,
        )
        from ProViCNet.util_functions.inference import (
            ProViCNet_data_preparation,
            ProViCNet_Inference,
            merge_cancer,
        )
        from ProViCNet.util_functions.Prostate_DataGenerator import US_MRI_Generator
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu dependencies/source cho ProViCNet; cài các gói trong requirements.txt upstream "
            "vào môi trường research riêng."
        ) from exc
    _UPSTREAM_MODULES = {
        "GetModel": GetModel,
        "FusionModalities": FusionModalities,
        "load_partial_weights": load_partial_weights,
        "US_MRI_Generator": US_MRI_Generator,
        "ProViCNet_Inference": ProViCNet_Inference,
        "ProViCNet_data_preparation": ProViCNet_data_preparation,
        "merge_cancer": merge_cancer,
    }
    return _UPSTREAM_MODULES


def _load_model(modality: str) -> Any:
    normalized = modality.strip().lower()
    cached = _MODEL_CACHE.get(normalized)
    if cached is not None:
        return cached
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(normalized)
        if cached is not None:
            return cached
        artifacts = ensure_provicnet_artifacts(normalized)
        import torch

        with _offline_dinov2_hub():
            upstream = _load_upstream_modules()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            def state_dict(path: Path) -> Mapping[str, Any]:
                data = torch.load(path, map_location=device, weights_only=True)
                if not isinstance(data, Mapping):
                    raise TypeError("Checkpoint ProViCNet không chứa state_dict hợp lệ.")
                return data

            if normalized == "mri":
                models = {}
                for sequence in ("T2", "ADC", "DWI"):
                    model = upstream["GetModel"](
                        "ProViCNet", 4, 3, 448, vit_backbone="dinov2_s_reg", contrastive=True
                    ).to(device)
                    model.load_state_dict(state_dict(artifacts[f"{sequence}_best.pth"]), strict=True)
                    model.eval()
                    models[sequence] = model
                fusion = upstream["FusionModalities"](
                    embedding_size=models["T2"].embedding_size,
                    target_channels=128,
                    num_classes=4,
                )
                fusion.load_state_dict(state_dict(artifacts["mpMRI_Fusion_best.pth"]), strict=True)
                upstream["load_partial_weights"](models["T2"].head.segmentation_conv, fusion.Stream_T2W.UpsampleModule)
                upstream["load_partial_weights"](models["ADC"].head.segmentation_conv, fusion.Stream_ADC.UpsampleModule)
                upstream["load_partial_weights"](models["DWI"].head.segmentation_conv, fusion.Stream_DWI.UpsampleModule)
                fusion.to(device).eval()
                cached = {"device": device, "models": models, "fusion": fusion}
            elif normalized == "trus":
                model = upstream["GetModel"](
                    "ProViCNet", 4, 9, 448, vit_backbone="dinov2_s_reg", contrastive=True, US=True
                ).to(device)
                model.load_state_dict(state_dict(artifacts["TRUS_best.pth"]), strict=True)
                model.eval()
                cached = {"device": device, "model": model}
            else:
                raise ValueError("ProViCNet chỉ hỗ trợ modality `mri` hoặc `trus`.")
        _MODEL_CACHE[normalized] = cached
        return cached


def _make_empty_cancer_mask(reference_path: Path, destination: Path) -> None:
    import SimpleITK as sitk

    reference = sitk.ReadImage(str(reference_path))
    mask = sitk.Image(reference.GetSize(), sitk.sitkUInt8)
    mask.CopyInformation(reference)
    sitk.WriteImage(mask, str(destination))


def _run_upstream(modality: str, paths: Mapping[str, Path], cancer_mask: Path) -> np.ndarray:
    import torch

    upstream = _load_upstream_modules()
    model_bundle = _load_model(modality)
    device = model_bundle["device"]
    args = SimpleNamespace(
        device=device,
        small_batchsize=16,
        ModelName="ProViCNet",
        nClass=4,
        nChannel=3 if modality == "mri" else 9,
        img_size=448,
        vit_backbone="dinov2_s_reg",
        contrastive=True,
    )
    if modality == "mri":
        generators = {
            sequence: upstream["US_MRI_Generator"](
                imageFileName=[str(paths[sequence.lower()])],
                glandFileName=[str(paths["gland_mask"])],
                cancerFileName=[str(cancer_mask)],
                modality="MRI",
                cancerTo2=False,
                Augmentation=False,
                img_size=448,
                nChannel=3,
                filter_background_prob={"MRI": 1.0, "TRUS": 1.0},
            )
            for sequence in ("T2", "ADC", "DWI")
        }
        prepared = upstream["ProViCNet_data_preparation"](0, args, generators, modality="MRI")
        if not isinstance(prepared, tuple) or len(prepared) != 5:
            raise ValueError("Không thể dựng batch mpMRI theo preprocessing upstream.")
        with torch.inference_mode():
            outputs = upstream["ProViCNet_Inference"](
                *prepared[:4], args, model_bundle["models"], model_bundle["fusion"], only_csPCa=False
            )
        probabilities = outputs[3]
    else:
        generator = upstream["US_MRI_Generator"](
            imageFileName=[str(paths["trus"])],
            glandFileName=[str(paths["gland_mask"])],
            cancerFileName=[str(cancer_mask)],
            modality="TRUS",
            cancerTo2=False,
            Augmentation=False,
            img_size=448,
            nChannel=9,
            filter_background_prob={"MRI": 1.0, "TRUS": 1.0},
        )
        prepared = upstream["ProViCNet_data_preparation"](0, args, {"TRUS": generator}, modality="TRUS")
        if not isinstance(prepared, tuple) or len(prepared) != 3:
            raise ValueError("Không thể dựng batch TRUS theo preprocessing upstream.")
        images, _, positions = prepared
        with torch.inference_mode():
            logits = model_bundle["model"](images, pos=positions).cpu()
            probabilities = upstream["merge_cancer"](torch.softmax(logits, dim=1))
    return probabilities.argmax(dim=1).detach().cpu().numpy().astype(np.uint8)


def predict_provicnet(
    modality: str,
    paths: Mapping[str, Path],
    output_path: str | Path,
    *,
    runner: Callable[[str, Mapping[str, Path], Path], np.ndarray] | None = None,
) -> ProViCNetResearchResult:
    """Run the official ProViCNet pipeline on declared aligned inputs and save a label mask."""
    normalized = modality.strip().lower()
    if normalized == "mri":
        validate_provicnet_mri_inputs(paths)
        reference_path = paths["t2"]
    elif normalized == "trus":
        validate_provicnet_trus_inputs(paths)
        reference_path = paths["trus"]
    else:
        raise ValueError("ProViCNet chỉ hỗ trợ modality `mri` hoặc `trus`.")
    ensure_provicnet_artifacts(normalized)

    import cv2
    import SimpleITK as sitk

    destination = Path(output_path)
    cancer_mask_path = destination.with_name("empty_cancer_reference.nii.gz")
    _make_empty_cancer_mask(reference_path, cancer_mask_path)
    try:
        labels = (runner or _run_upstream)(normalized, paths, cancer_mask_path)
    finally:
        cancer_mask_path.unlink(missing_ok=True)

    source_image = sitk.ReadImage(str(reference_path))
    original_size = source_image.GetSize()
    n_channel = 3 if normalized == "mri" else 9
    padding = n_channel // 2 if original_size[2] < n_channel * 2 else 0
    expected_shape = (original_size[2] + padding * 2, 448, 448)
    if labels.ndim != 3 or labels.shape != expected_shape or not np.isin(np.unique(labels), (0, 1, 2)).all():
        raise RuntimeError("ProViCNet output không khớp mask 3 lớp hoặc số lát đầu vào.")
    labels = labels[padding : padding + original_size[2]]
    restored = np.stack(
        [cv2.resize(slice_labels, (original_size[0], original_size[1]), interpolation=cv2.INTER_NEAREST) for slice_labels in labels]
    ).astype(np.uint8)
    mask_image = sitk.GetImageFromArray(restored)
    mask_image.CopyInformation(source_image)
    sitk.WriteImage(mask_image, str(destination), useCompression=True)
    counts = np.bincount(restored.ravel(), minlength=3)
    return ProViCNetResearchResult(
        modality=normalized,
        output_path=destination,
        voxel_counts={name: int(counts[index]) for index, name in enumerate(CLASS_LABELS)},
    )