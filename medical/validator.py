from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.chat_ui.paths import PROJECT_ROOT
from medical.dataset import supported_medical_modalities_for_target
from utils.file_utils import load_yaml

DEFAULT_MIN_CONFIDENCE = 0.70

_DEFAULT_ALLOWED_EXTENSIONS = [
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".dcm",
    ".nii", ".nii.gz", ".mha", ".mhd", ".mp4", ".avi", ".mov", ".mkv",
]

_MODALITY_LABEL_TO_CANONICAL = {
    "Mammogram": "mammogram",
    "Siêu âm vú": "ultrasound",
    "MRI vú": "mri",
    "X-quang ngực": "xray",
    "CT ngực": "ct",
    "MRI tuyến tiền liệt": "mri",
    "MRI trực tràng": "mri",
    "Nội soi đại tràng": "endoscopy",
    "CT ngực-bụng-chậu": "ct",
    "EUS": "eus",
    "PET/CT": "pet_ct",
    "PET": "pet_ct",
    "Nội soi": "endoscopy",
    "Siêu âm": "ultrasound",
    "CT": "ct",
    "MRI": "mri",
    "MRI não": "mri",
    "CT sọ não": "ct",
    "PET/CT não": "pet_ct",
    "CT thận": "ct",
    "MRI thận": "mri",
    "Siêu âm thận": "ultrasound",
    "PET/CT thận": "pet_ct",
    "CT tụy": "ct",
    "MRI tụy": "mri",
    "PET/CT tụy": "pet_ct",
    "Siêu âm tuyến giáp": "ultrasound",
    "Colonoscopy": "endoscopy",
    "colonoscopy": "endoscopy",
    "CT tuyến giáp": "ct",
    "MRI tuyến giáp": "mri",
    "PET/CT tuyến giáp": "pet_ct",
    "Ảnh soi cổ tử cung": "colposcopy",
    "Histopathology": "histopathology",
    "histopathology": "histopathology",
    "Histology": "histopathology",
    "histology": "histopathology",
}

_TARGET_LABEL_TO_CANONICAL = {
    "liver": "liver",
    "lung": "lung",
    "breast": "breast",
    "stomach": "stomach",
    "colorectal": "colorectal",
    "prostate": "prostate",
    "cervical": "cervix",
    "brain": "brain",
    "kidney": "kidney",
    "pancreas": "pancreas",
    "thyroid": "thyroid",
}

_MODALITY_TO_TARGET_KEY = {
    "Mammogram": "breast",
    "Siêu âm vú": "breast",
    "MRI vú": "breast",
    "X-quang ngực": "lung",
    "CT ngực": "lung",
    "MRI tuyến tiền liệt": "prostate",
    "MRI trực tràng": "colorectal",
    "Nội soi đại tràng": "colorectal",
    "CT ngực-bụng-chậu": "colorectal",
    "EUS": "stomach",
    "PET/CT": "lung",
    "PET": "lung",
    "Nội soi": "stomach",
    "Siêu âm": "liver",
    "CT": "liver",
    "MRI": "liver",
    "MRI não": "brain",
    "CT sọ não": "brain",
    "PET/CT não": "brain",
    "CT thận": "kidney",
    "MRI thận": "kidney",
    "Siêu âm thận": "kidney",
    "PET/CT thận": "kidney",
    "CT tụy": "pancreas",
    "MRI tụy": "pancreas",
    "PET/CT tụy": "pancreas",
    "Siêu âm tuyến giáp": "thyroid",
    "CT tuyến giáp": "thyroid",
    "MRI tuyến giáp": "thyroid",
    "PET/CT tuyến giáp": "thyroid",
    "Ảnh soi cổ tử cung": "cervical",
}

_DICOM_MODALITY_MAP = {
    "CT": "ct",
    "MR": "mri",
    "US": "ultrasound",
    "PT": "pet_ct",
    "MG": "mammogram",
    "CR": "xray",
    "DX": "xray",
    "XA": "xray",
}

_DEFAULT_MODALITY_TUNING: dict[str, float | str] = {
    "certainty_threshold": 0.55,
    "medium_threshold": 0.45,
    "quality_threshold": 0.45,
    "contrast_boost": 1.0,
    "normalize": "default",
}

SUPPORTED_MAPPING = {
    "brain": supported_medical_modalities_for_target("brain"),
    "liver": supported_medical_modalities_for_target("liver"),
    "lung": supported_medical_modalities_for_target("lung"),
    "breast": supported_medical_modalities_for_target("breast"),
    "stomach": supported_medical_modalities_for_target("stomach"),
    "colorectal": supported_medical_modalities_for_target("colorectal"),
    "prostate": supported_medical_modalities_for_target("prostate"),
    "cervix": supported_medical_modalities_for_target("cervical"),
    "kidney": supported_medical_modalities_for_target("kidney"),
    "pancreas": supported_medical_modalities_for_target("pancreas"),
    "thyroid": supported_medical_modalities_for_target("thyroid"),
}

DEFAULT_MEDICAL_SETTINGS_PATH = PROJECT_ROOT / "config/medical_settings.yaml"


def _collect_image_text(image_path: str) -> str:
    from medical.dataset import _collect_dicom_text, resolve_medical_upload_path

    source = Path(image_path)
    parts = [source.name, *source.parts[-3:]]
    if source.is_dir():
        try:
            candidate = resolve_medical_upload_path(source)
        except Exception:
            candidate = None
        if candidate is not None and candidate.is_file():
            parts.append(_collect_dicom_text(candidate))
        return " ".join(parts)
    parts.append(_collect_dicom_text(source))
    return " ".join(parts)


def _score_hint_confidence(normalized_text: str, hints, target_label):
    from medical.dataset import _find_first_matching_hint

    if target_label is None:
        target_label = _find_first_matching_hint(normalized_text, hints)
    if target_label is None:
        return 0.0
    padded = f" {normalized_text} "
    terms = []
    for label, ts in hints:
        if label == target_label:
            terms = list(ts)
            break
    if not terms:
        return 0.0
    matches = sum(1 for term in terms if term in padded)
    if matches == 0:
        return 0.0
    return matches / len(terms)


def _fallback_modality_label(normalized_text: str) -> str | None:
    padded = f" {normalized_text} "
    patterns = (
        ("Mammogram", r"\bmammo(?:gram)?\b"),
        ("MRI", r"\bmri\b"),
        ("CT", r"\bct\b"),
        ("X-quang ngực", r"\bcxr\b|\bxray\b|\bchest radiograph\b"),
        ("Siêu âm", r"\bultrasound\b|\bsonography\b"),
        ("Nội soi đại tràng", r"\bcolonoscopy\b"),
        ("Nội soi", r"\bendoscopy\b|\begd\b|\bgastroscopy\b"),
        ("EUS", r"\beus\b"),
        ("PET/CT", r"\bpet\s*/?\s*ct\b|\bpetct\b"),
        ("PET", r"\bpet\b"),
        ("Ảnh soi cổ tử cung", r"\bcolposcopy\b|\bcervical photo\b"),
    )
    for label, pattern in patterns:
        if re.search(pattern, padded):
            return label
    return None


def _canonical_modality(label):
    if label is None:
        return None
    canonical = _MODALITY_LABEL_TO_CANONICAL.get(label)
    if canonical is not None:
        return canonical



    lowered = label.lower()
    if lowered in {"ct", "mri", "xray", "ultrasound", "mammogram", "endoscopy", "colonoscopy", "colposcopy", "pet_ct", "eus", "histopathology"}:
        if lowered == "colonoscopy":
            return "endoscopy"
        return lowered
    if lowered.startswith(("pet/ct", "pet")) or "pet ct" in lowered:
        return "pet_ct"
    if lowered.startswith("ct"):
        return "ct"
    if lowered.startswith("mri"):
        return "mri"
    if lowered.startswith("eus"):
        return "eus"
    if "noi soi dai trang" in lowered or "nội soi đại tràng" in lowered:
        return "colonoscopy"
    if "noi soi" in lowered or "nội soi" in lowered:
        return "endoscopy"
    if lowered.startswith("sieu am") or "siêu âm" in lowered:
        return "ultrasound"
    if lowered.startswith("x-quang") or "x quang" in lowered:
        return "xray"
    if lowered.startswith("mammogram") or "mammo" in lowered:
        return "mammogram"
    if "colposcopy" in lowered or "soi cổ tử cung" in lowered or "soi co tu cung" in lowered:
        return "colposcopy"
    return None


def _canonical_body_region(label):
    if label is None:
        return None
    mapped = _MODALITY_TO_TARGET_KEY.get(label)
    if mapped is not None:
        return _TARGET_LABEL_TO_CANONICAL.get(mapped, mapped)
    from medical.cancer_catalog import COMMON_CANCER_TARGETS
    for target in COMMON_CANCER_TARGETS:
        if target.key == label:
            return _TARGET_LABEL_TO_CANONICAL.get(label, label)
        if target.label == label:
            return _TARGET_LABEL_TO_CANONICAL.get(target.key, target.key)
    return _TARGET_LABEL_TO_CANONICAL.get(label, label)


@lru_cache(maxsize=1)
def _load_modality_tuning_from_config() -> dict[str, dict[str, float | str]]:
    try:
        settings = load_yaml(DEFAULT_MEDICAL_SETTINGS_PATH).get("medical", {})
    except Exception:
        settings = {}
    tuning = settings.get("modality_tuning", {})
    return tuning if isinstance(tuning, dict) else {}


def _normalize_tuning_block(block: dict[str, Any] | None) -> dict[str, float | str]:
    merged: dict[str, float | str] = dict(_DEFAULT_MODALITY_TUNING)
    if isinstance(block, dict):
        for key, value in block.items():
            if key in merged and value is not None and isinstance(value, (int, float, str)):
                merged[key] = value
    return merged


def get_modality_tuning(modality: str | None, tuning_settings: dict[str, Any] | None = None) -> dict[str, float | str]:
    source = tuning_settings if tuning_settings else _load_modality_tuning_from_config()
    default_block = _normalize_tuning_block(source.get("default") if isinstance(source, dict) else None)
    modality_key = (modality or "").lower()
    if isinstance(source, dict) and modality_key in source:
        return _normalize_tuning_block({**default_block, **source[modality_key]})
    return default_block


def _infer_body_region_from_text(source, normalized_text: str, modality_label: str | None = None):
    from medical.dataset import (
        _DICOM_BODY_PART_TO_TARGET,
        _TARGET_HINTS,
        _find_first_matching_hint,
    )

    target_key = _find_first_matching_hint(normalized_text, _TARGET_HINTS)
    if target_key is not None:
        return target_key, 0.9

    if source.suffix.lower() == ".dcm":
        try:
            import pydicom

            ds = pydicom.dcmread(str(source), stop_before_pixels=True, force=True)
            body_part = str(getattr(ds, "BodyPartExamined", "")).upper()
            if body_part:
                mapped = _DICOM_BODY_PART_TO_TARGET.get(body_part)
                if mapped is not None:
                    return mapped, 0.95
        except Exception:
            pass

    if modality_label is not None:
        from medical.dataset import (
            _MODALITY_TO_TARGET_KEY as DATASET_MODALITY_TO_TARGET_KEY,
        )

        mapped = DATASET_MODALITY_TO_TARGET_KEY.get(modality_label)
        if mapped is not None and modality_label not in {"CT", "MRI", "PET", "Siêu âm", "Nội soi"}:
            return mapped, 0.75

    if modality_label is not None:
        mapped = _MODALITY_TO_TARGET_KEY.get(modality_label)
        if mapped is not None and modality_label not in {"CT", "MRI", "PET", "Siêu âm", "Nội soi"}:
            return mapped, 0.75

    return None, 0.0


@dataclass(frozen=True)
class ValidationResult:
    status: str
    error_code: str | None = None
    message: str | None = None
    modality: str | None = None
    body_region: str | None = None
    modality_confidence: float = 0.0
    body_region_confidence: float = 0.0
    quality_warnings: tuple[str, ...] = ()


def _is_size_only_warning(warnings: list[str] | tuple[str, ...]) -> bool:
    return bool(warnings) and all("kích thước" in warning.lower() for warning in warnings)


_GRAYSCALE_MODALITIES = frozenset({"ct", "mri", "xray", "mammogram", "ultrasound"})
_GRAYSCALE_ONLY_TARGETS = frozenset({"brain", "liver", "lung", "breast", "prostate", "kidney", "pancreas", "thyroid"})
_NON_MEDICAL_COCO_CLASSES = frozenset({
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
})


@lru_cache(maxsize=1)
def _load_coco_guard_model_path() -> Path | None:
    """Get COCO guard model path from config, with fallback to default."""
    try:
        settings = load_yaml(DEFAULT_MEDICAL_SETTINGS_PATH).get("medical", {})
    except Exception:
        settings = {}
    path_str = settings.get("coco_guard_model_path")
    if path_str:
        path = Path(path_str)
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path
    # Default fallback
    return PROJECT_ROOT / "models" / "pretrained" / "yolo11n.pt"


@lru_cache(maxsize=1)
def _load_coco_guard_model() -> Any | None:
    model_path = _load_coco_guard_model_path()
    if model_path is None or not model_path.is_file():
        return None
    try:
        import os
        import tempfile
        os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())
        from ultralytics import YOLO
        return YOLO(str(model_path))
    except Exception:
        return None


def _validate_video_frames(
    video_path: Path,
    expected_modality: str | None,
    expected_target: str | None,
    *,
    max_frames: int = 5,
) -> str | None:
    """Sample frames from video and validate each as medical image.
    
    Samples up to max_frames frames evenly distributed across the video.
    Returns first rejection reason found, or None if all frames pass.
    """
    try:
        import cv2
    except ImportError:
        # OpenCV not available, skip video validation
        return None
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return "Không thể mở file video."
    
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return "Video không có frame hợp lệ."
        
        # Sample frames evenly across the video
        frame_indices = [int(i * total_frames / (max_frames + 1)) for i in range(1, max_frames + 1)]
        frame_indices = [idx for idx in frame_indices if idx < total_frames]
        
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Run same validation as for images
            arr = frame_rgb
            if arr.size == 0 or arr.ndim != 3 or arr.shape[2] < 3:
                return f"Frame {frame_idx}: ảnh không hợp lệ hoặc rỗng."
            
            r = arr[:, :, 0].astype(float)
            g = arr[:, :, 1].astype(float)
            b = arr[:, :, 2].astype(float)
            channel_diff = float(np.mean([np.abs(r - g), np.abs(g - b), np.abs(r - b)]))
            gray = np.mean(arr[:, :, :3].astype(float), axis=2)
            mean_val = float(np.mean(gray))
            std_val = float(np.std(gray))
            black_ratio = float(np.sum(gray < 20)) / gray.size
            local_var = float(np.var(gray[::10, ::10])) if gray.shape[0] > 10 and gray.shape[1] > 10 else 0.0

            if std_val < 5.0 or (mean_val < 5.0 and std_val < 5.0) or (mean_val > 250.0 and std_val < 5.0):
                return f"Frame {frame_idx}: ảnh trống hoặc đơn sắc."
            
            if (100 < mean_val < 150 and 30 < std_val < 70
                    and 1000 < local_var < 5000 and 10 < channel_diff < 50 and black_ratio < 0.05):
                return f"Frame {frame_idx}: ảnh nhiễu ngẫu nhiên."
            
            if channel_diff > 25.0:
                if expected_modality in _GRAYSCALE_MODALITIES or (
                    expected_modality is None and expected_target in _GRAYSCALE_ONLY_TARGETS
                ):
                    return f"Frame {frame_idx}: ảnh màu không khớp loại ảnh y khoa dạng xám."
                mean_r, mean_g, mean_b = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))
                is_mucosa = mean_r > 60 and mean_r > mean_g * 1.15 and mean_r > mean_b * 1.15
                is_histopathology = mean_r > mean_g * 1.05 and mean_b > mean_g * 1.05
                if not (is_mucosa or is_histopathology):
                    return f"Frame {frame_idx}: ảnh màu thông thường không khớp đặc trưng ảnh y khoa."
            
            # COCO check for this frame
            is_grayscale_image = channel_diff <= 5.0
            if is_grayscale_image and expected_modality in _GRAYSCALE_MODALITIES and expected_target in _GRAYSCALE_ONLY_TARGETS:
                coco_conf_threshold = 0.70
            else:
                coco_conf_threshold = 0.40
            
            coco_model = _load_coco_guard_model()
            if coco_model is not None:
                try:
                    # Save frame temporarily for COCO model
                    import os
                    import tempfile
                    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                        cv2.imwrite(tmp.name, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
                        temp_path = tmp.name
                    try:
                        results = coco_model.predict(temp_path, conf=0.40, verbose=False)
                        for res in results:
                            names = getattr(res, "names", {}) or {}
                            for box in getattr(res, "boxes", []) or []:
                                cls_id = int(box.cls[0])
                                label = str(names.get(cls_id, "")).lower()
                                conf = float(box.conf[0])
                                if label in _NON_MEDICAL_COCO_CLASSES and conf >= coco_conf_threshold:
                                    return f"Frame {frame_idx}: phát hiện đối tượng đời thường ({label}, {conf:.0%})."
                    finally:
                        os.unlink(temp_path)
                except Exception:
                    pass
        
        return None
    finally:
        cap.release()


def detect_non_medical_image(
    image_path: str | Path,
    *,
    expected_modality: str | None = None,
    expected_target: str | None = None,
    explicit_medical_selection: bool = False,
) -> str | None:
    """Trả về lý do từ chối nếu ảnh 2D rõ ràng không phải ảnh y khoa, ngược lại trả về None.
    
    For video files, samples frames at regular intervals and runs validation on each.
    """
    source = Path(image_path)
    if not source.is_file():
        return None
    suffix = source.suffix.lower()
    
    # Handle video files by sampling frames
    if suffix in {".mp4", ".avi", ".mov", ".mkv"}:
        return _validate_video_frames(source, expected_modality, expected_target)
    
    if suffix in {".dcm", ".nii", ".gz", ".mha", ".mhd"}:
        return None

    try:
        with Image.open(source) as img:
            arr = np.array(img.convert("RGB"))
    except Exception:
        return None

    if arr.size == 0 or arr.ndim != 3 or arr.shape[2] < 3:
        return "Ảnh không hợp lệ hoặc rỗng."

    r = arr[:, :, 0].astype(float)
    g = arr[:, :, 1].astype(float)
    b = arr[:, :, 2].astype(float)
    channel_diff = float(np.mean([np.abs(r - g), np.abs(g - b), np.abs(r - b)]))
    gray = np.mean(arr[:, :, :3].astype(float), axis=2)
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))
    black_ratio = float(np.sum(gray < 20)) / gray.size
    local_var = float(np.var(gray[::10, ::10])) if gray.shape[0] > 10 and gray.shape[1] > 10 else 0.0
    mean_r, mean_g, mean_b = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))
    # Tông niêm mạc (nội soi/soi cổ tử cung): đỏ chiếm ưu thế.
    is_mucosa_tone = (
        channel_diff > 18.0 and mean_r > 60 and mean_r > mean_g * 1.15 and mean_r > mean_b * 1.15
    )

    if std_val < 5.0 or (mean_val < 5.0 and std_val < 5.0) or (mean_val > 250.0 and std_val < 5.0):
        return "Ảnh trống hoặc đơn sắc, không phải ảnh y khoa."

    if (100 < mean_val < 150 and 30 < std_val < 70
            and 1000 < local_var < 5000 and 10 < channel_diff < 50 and black_ratio < 0.05):
        return "Ảnh nhiễu ngẫu nhiên, không phải ảnh y khoa."

    if channel_diff > 25.0:
        if expected_modality in _GRAYSCALE_MODALITIES or (
            expected_modality is None and expected_target in _GRAYSCALE_ONLY_TARGETS
        ):
            return "Ảnh màu thông thường không khớp với loại ảnh y khoa dạng xám (CT/MRI/X-quang/Siêu âm/Mammogram)."
        mean_r, mean_g, mean_b = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))
        is_histopathology = mean_r > mean_g * 1.05 and mean_b > mean_g * 1.05
        if not (is_mucosa_tone or is_histopathology):
            return "Ảnh màu thông thường không khớp đặc trưng ảnh y khoa."

    # Skip COCO check only for truly grayscale images (low channel_diff) 
    # when user explicitly selected grayscale target/modality
    # This avoids false positives like "clock" in brain MRI
    is_grayscale_image = channel_diff <= 5.0
    is_grayscale_medical = (
        is_grayscale_image
        and expected_modality in _GRAYSCALE_MODALITIES
        and expected_target in _GRAYSCALE_ONLY_TARGETS
    )
    if is_grayscale_medical and explicit_medical_selection:
        # COCO guard báo nhầm trên ảnh xám y khoa thật (đo được "clock" tới 0.88
        # trên MRI não E:/data), nên tin lựa chọn target+modality do người dùng chỉ định.
        return None
    coco_conf_threshold = 0.70 if is_grayscale_medical else 0.40

    coco_model = _load_coco_guard_model()
    if coco_model is not None:
        try:
            results = coco_model.predict(str(source), conf=0.40, verbose=False)
            for res in results:
                names = getattr(res, "names", {}) or {}
                for box in getattr(res, "boxes", []) or []:
                    cls_id = int(box.cls[0])
                    label = str(names.get(cls_id, "")).lower()
                    conf = float(box.conf[0])
                    threshold = coco_conf_threshold
                    if is_mucosa_tone and label == "person":
                        # Ảnh nội soi/soi niêm mạc hay bị YOLO COCO nhận nhầm là người (đo thực tế ≤ 0.68).
                        threshold = max(threshold, 0.85)
                    if label in _NON_MEDICAL_COCO_CLASSES and conf >= threshold:
                        return f"Phát hiện đối tượng đời thường ({label}, {conf:.0%}), không phải ảnh y khoa."
        except Exception:
            pass

    return None


def assess_image_quality(image_path: str | Path) -> tuple[list[str], float]:
    source = Path(image_path)
    if not source.exists():
        return ["Không thể đọc ảnh để đánh giá chất lượng đầu vào."], 0.0

    image = None
    if source.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        capture = cv2.VideoCapture(str(source))
        try:
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count > 1:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
            ok, frame = capture.read()
        finally:
            capture.release()
        if ok and frame is not None:
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            return ["Không thể đọc video để đánh giá chất lượng đầu vào."], 0.0
    elif source.suffix.lower() == ".dcm":
        try:
            import pydicom

            ds = pydicom.dcmread(str(source), force=True)
            pixel_array = ds.pixel_array
            if pixel_array is None:
                raise ValueError("No pixel data")
            if pixel_array.ndim == 2:
                image = np.stack([pixel_array] * 3, axis=-1)
            else:
                image = np.asarray(pixel_array)
            if np.issubdtype(image.dtype, np.integer):
                info = np.iinfo(image.dtype)  # type: ignore[type-var]
                image = np.clip(image, 0, info.max)
                image = image.astype(np.float32)
                image = (image - image.min()) / max(image.max() - image.min(), 1.0) * 255.0
                image = image.astype(np.uint8)
            else:
                image = np.clip(image, 0, 255)
        except Exception:
            return ["Không thể đọc ảnh để đánh giá chất lượng đầu vào."], 0.0
    else:
        try:
            with Image.open(source) as img:
                image = np.array(img.convert("RGB"))
        except Exception:
            return ["Không thể đọc ảnh để đánh giá chất lượng đầu vào."], 0.0

    if image is None or image.size == 0:
        return ["Ảnh rỗng hoặc không đọc được."], 0.0

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape[:2]
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    warnings: list[str] = []

    if min(height, width) < 256:
        warnings.append("kích thước ảnh quá nhỏ để phân tích chính xác")

    # Ngưỡng blur thấp hơn cho ảnh y khoa (MRI/CT thường mịn hơn ảnh camera)
    # Sử dụng ngưỡng 30 thay vì 60 để tránh cảnh báo sai cho MRI
    if blur_score < 30:
        warnings.append("ảnh quá mờ")
    if contrast < 20:
        warnings.append("độ tương phản thấp (contrast)")

    # Độ sáng: chỉ cảnh báo nếu ảnh rõ ràng quá tối hoặc quá sáng
    # Ảnh MRI/CT có nền đen là bình thường, nên chỉ cảnh báo khi cực kỳ tối
    if brightness < 20:
        warnings.append("ảnh quá tối")
    if brightness > 240:
        warnings.append("ảnh quá sáng")

    quality_score = min(1.0, max(0.0, 0.35 + (blur_score / 300.0) * 0.3 + (contrast / 100.0) * 0.2 + (1.0 - abs(brightness - 128) / 128.0) * 0.15))
    return warnings, quality_score




def _validate_single_file_strict(source, allowed, min_confidence):
    from medical.dataset import (
        _DICOM_MODALITY_MAP,
        _MODALITY_HINTS,
        _MODALITY_TO_TARGET_KEY,
        _TARGET_HINTS,
        _find_first_matching_hint,
        _normalize_medical_text,
    )

    raw_text = _collect_image_text(source)
    normalized = _normalize_medical_text(raw_text)

    modality_label = _find_first_matching_hint(normalized, _MODALITY_HINTS)
    modality_confidence = _score_hint_confidence(normalized, _MODALITY_HINTS, modality_label)

    if modality_label is None and source.suffix.lower() == ".dcm":
        try:
            import pydicom

            ds = pydicom.dcmread(str(source), stop_before_pixels=True, force=True)
            dicom_modality = getattr(ds, "Modality", "").upper()
            mapped_modality = _DICOM_MODALITY_MAP.get(dicom_modality)
            if mapped_modality:
                modality_label = mapped_modality
                modality_confidence = 0.9
        except Exception:
            pass

    if modality_label is None:
        try:
            from medical.dataset import guess_modality_from_pixels
            guessed = guess_modality_from_pixels(source)
            if guessed:
                modality_label = guessed
                # Tăng confidence cho pixel analysis để giảm warning không cần thiết
                # MRI/CT có rules rõ ràng nên confidence cao hơn
                if guessed in ("MRI", "CT"):
                    modality_confidence = 0.6
                else:
                    modality_confidence = 0.5
        except Exception:
            pass

    target_key_hint = _find_first_matching_hint(normalized, _TARGET_HINTS)
    if modality_label is None and target_key_hint == "cervical" and any(term in normalized for term in (" pap ", " hpv ")):
        return ValidationResult(
            status="error",
            error_code="NON_IMAGE_CERVICAL_INPUT",
            message="Pap, HPV, colposcopy và các dấu hiệu lâm sàng tương tự không phải ảnh y khoa để đưa qua cùng pipeline này.",
            body_region="cervical",
        )

    canonical_modality = _canonical_modality(modality_label)
    if canonical_modality is None:
        target_key_hint = _find_first_matching_hint(normalized, _TARGET_HINTS)
        if target_key_hint == "cervical" and any(term in normalized for term in (" pap ", " hpv ")):
            return ValidationResult(
                status="error",
                error_code="NON_IMAGE_CERVICAL_INPUT",
            message="Pap, HPV, colposcopy và các dấu hiệu lâm sàng tương tự không phải ảnh y khoa để đưa qua cùng pipeline này.",
            body_region="cervical",
        )
        warnings, quality_score = assess_image_quality(source)
        return ValidationResult(
            status="uncertain",
            error_code="UNKNOWN_IMAGE_TYPE",
            message="Không xác định được loại ảnh, pipeline vẫn tiếp tục phân tích nhưng kết quả có thể không chính xác.",
            quality_warnings=tuple(warnings),
        )

    tuning = get_modality_tuning(canonical_modality)
    if modality_confidence < min_confidence:
        return ValidationResult(
            status="uncertain",
            error_code="LOW_CONFIDENCE",
            message="Không đủ độ tin cậy để xác định loại ảnh một cách chắc chắn. Hãy dùng ảnh rõ hơn hoặc có thêm thông tin mô tả.",
            modality=canonical_modality,
            modality_confidence=modality_confidence,
        )

    target_key, target_hint_confidence = _infer_body_region_from_text(source, normalized, modality_label)
    if target_key is None:
        target_key = _find_first_matching_hint(normalized, _TARGET_HINTS)

    canonical_body = _canonical_body_region(target_key)
    if canonical_body is None:
        return ValidationResult(
            status="uncertain",
            error_code="UNKNOWN_BODY_REGION",
            message="Không xác định được vùng cơ thể trong ảnh, pipeline vẫn tiếp tục phân tích.",
        )

    if target_key == "cervical" and modality_label is None and any(term in normalized for term in (" pap ", " hpv ")):
        return ValidationResult(
            status="error",
            error_code="NON_IMAGE_CERVICAL_INPUT",
            message="Pap, HPV, colposcopy và các dấu hiệu lâm sàng tương tự không phải ảnh y khoa để đưa qua cùng pipeline này.",
            body_region="cervical",
        )

    supported_modalities = SUPPORTED_MAPPING.get(canonical_body)
    if not supported_modalities:
        return ValidationResult(
            status="uncertain",
            error_code="UNSUPPORTED_BODY_REGION",
            message="Vùng cơ thể này chưa được hệ thống hỗ trợ, pipeline vẫn tiếp tục phân tích.",
        )
    if canonical_modality not in supported_modalities:
        return ValidationResult(
            status="uncertain",
            error_code="UNSUPPORTED_IMAGE_FOR_CANCER_TYPE",
            message="Loại ảnh này không được hỗ trợ cho nhóm ung thư cần nhận diện, pipeline vẫn tiếp tục phân tích.",
        )

    body_confidence = _score_hint_confidence(normalized, _TARGET_HINTS, target_key)
    if target_key is not None and target_hint_confidence > 0.0:
        body_confidence = max(body_confidence, target_hint_confidence)
    if target_key and modality_label and modality_label in _MODALITY_TO_TARGET_KEY and _MODALITY_TO_TARGET_KEY[modality_label] == target_key:
        body_confidence = max(body_confidence, 0.80)
    if body_confidence < min_confidence:
        return ValidationResult(
            status="uncertain",
            error_code="LOW_CONFIDENCE",
            message="Không đủ độ tin cậy để xác định vùng cơ thể. Hãy cung cấp ảnh có góc chụp rõ và vùng quan tâm được thấy đầy đủ.",
            modality=canonical_modality,
            body_region=canonical_body,
            modality_confidence=modality_confidence,
            body_region_confidence=body_confidence,
        )

    warnings, quality_score = assess_image_quality(source)
    quality_warnings = tuple(warnings)
    status = "success"
    if quality_warnings and quality_score < float(tuning["quality_threshold"]) and not _is_size_only_warning(quality_warnings):
        status = "uncertain"
    if status == "uncertain" and quality_warnings and (modality_confidence >= min_confidence or body_confidence >= min_confidence):
        status = "success"

    return ValidationResult(
        status=status,
        modality=canonical_modality,
        body_region=canonical_body,
        modality_confidence=modality_confidence,
        body_region_confidence=body_confidence,
        quality_warnings=quality_warnings,
    )


def validate_image(image_path, allowed_extensions=None, min_confidence=DEFAULT_MIN_CONFIDENCE):
    allowed = frozenset(allowed_extensions or _DEFAULT_ALLOWED_EXTENSIONS)
    source = Path(image_path)

    suffix = source.suffix.lower()
    if suffix == ".gz" and source.name.lower().endswith(".nii.gz"):
        suffix = ".nii.gz"
    if suffix not in allowed:
        if source.is_dir():
            return _validate_directory(source, allowed, min_confidence)
        return ValidationResult(
            status="error",
            error_code="INVALID_FILE_FORMAT",
            message="Định dạng file không được hỗ trợ. Chỉ chấp nhận jpg, jpeg, png, dcm, nii, nii.gz.",
        )

    if not source.exists():
        return ValidationResult(
            status="error",
            error_code="IMAGE_READ_FAILED",
            message="Không tìm thấy file ảnh. Vui lòng tải lại ảnh hợp lệ.",
        )

    if source.is_dir():
        return _validate_directory(source, allowed, min_confidence)

    try:
        if source.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
            capture = cv2.VideoCapture(str(source))
            ok, frame = capture.read()
            capture.release()
            if not ok or frame is None:
                raise ValueError("Video không có khung hình đọc được.")
        elif source.suffix.lower() not in {".dcm", ".nii", ".nii.gz"}:
            with Image.open(source) as img:
                img.convert("RGB")
    except Exception:
        if source.suffix.lower() in {".dcm", ".nii", ".nii.gz"}:
            pass
        else:
            return ValidationResult(
                status="error",
                error_code="IMAGE_READ_FAILED",
                message="Không thể đọc ảnh. Vui lòng tải lại ảnh hợp lệ.",
            )

    return _validate_single_file_strict(source, allowed, min_confidence)


def _validate_directory(source, allowed, min_confidence):
    from medical.dataset import _medical_upload_suffix

    candidates = sorted(
        candidate
        for candidate in source.rglob("*")
        if candidate.is_file() and _medical_upload_suffix(candidate) in allowed
    )
    if not candidates:
        return ValidationResult(
            status="error",
            error_code="INVALID_FILE_FORMAT",
            message="Thư mục không chứa file ảnh hợp lệ. Chỉ chấp nhận jpg, jpeg, png, dcm, nii, nii.gz.",
        )

    dicom_candidates = [c for c in candidates if _medical_upload_suffix(c) == ".dcm"]
    if dicom_candidates:
        representative = dicom_candidates[len(dicom_candidates) // 2]
    else:
        representative = candidates[0]

    result = _validate_single_file_strict(representative, allowed, min_confidence)
    if result.status == "uncertain" and result.quality_warnings and _is_size_only_warning(result.quality_warnings):
        return ValidationResult(
            status="success",
            error_code=result.error_code,
            message=result.message,
            modality=result.modality,
            body_region=result.body_region,
            modality_confidence=result.modality_confidence,
            body_region_confidence=result.body_region_confidence,
            quality_warnings=result.quality_warnings,
        )
    return result
