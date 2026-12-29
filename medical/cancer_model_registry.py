"""Registry nhẹ cho model theo từng nhóm ung thư."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sys
from pathlib import Path

from app.chat_ui.paths import PROJECT_ROOT
from medical.cancer_catalog import COMMON_CANCER_TARGETS

logger = logging.getLogger(__name__)

DEMO_MODE = os.environ.get("ONCOVISION_DEMO") == "1"
"""Biến môi trường ONCOVISION_DEMO=1 bật chế độ demo: không yêu cầu license/hash/evaluation,
không nạp trọng số thật khi probe. CHỈ DÙNG CHO DEV/DEMO, KHÔNG DÙNG CHO CHẨN ĐOÁN LÂM SÀNG."""


def _demo_conflicts_with_production(demo_mode: bool, environment: str | None) -> bool:
    return demo_mode and (environment or "").strip().lower() in {"prod", "production"}


if _demo_conflicts_with_production(DEMO_MODE, os.environ.get("ONCOVISION_ENV")):
    raise RuntimeError(
        "ONCOVISION_DEMO=1 không được phép trong môi trường production vì nới lỏng admission model. "
        "Tắt ONCOVISION_DEMO hoặc dùng catalog đã admission đầy đủ."
    )

# target_model_paths trả key "volume_model" (không phải "volume") cho kind volume.
_KIND_PATH_KEY = {"classifier": "classifier", "detector": "detector", "volume": "volume_model"}


def _demo_entry_defaults(entry: dict) -> dict:
    """Điền metadata demo đủ format cho entry thiếu trường bắt buộc (chỉ trong demo mode)."""
    entry = dict(entry)
    if not entry.get("repo"):
        entry["repo"] = "demo://local"
    if not entry.get("file"):
        entry["file"] = "classifier.pt"
    if not entry.get("sha256"):
        entry["sha256"] = "0" * 64
    if not entry.get("license"):
        entry["license"] = "Demo (NOT FOR CLINICAL USE)"
    if not entry.get("license_evidence"):
        entry["license_evidence"] = "https://example.com/oncovision-demo"
    if not isinstance(entry.get("labels"), list) or not entry["labels"]:
        entry["labels"] = ["demo"]
    evaluation = entry.get("evaluation")
    if not isinstance(evaluation, dict):
        evaluation = {}
    evaluation.setdefault("dataset", "demo")
    evaluation.setdefault("modality", entry.get("modality"))
    evaluation.setdefault("patient_split", True)
    evaluation.setdefault("metrics", {"demo_accuracy": 0.0})
    evaluation.setdefault("report_sha256", "0" * 64)
    evaluation.setdefault("report_url", "https://example.com/oncovision-demo")
    entry["evaluation"] = evaluation
    return entry


def _validate_demo_entry(entry: object) -> None:
    """Validate nhẹ cho demo mode: chỉ bắt target/kind/modality, bỏ qua license/hash/evaluation."""
    if not isinstance(entry, dict):
        raise TypeError("mỗi entry phải là object JSON")
    if not isinstance(entry.get("target"), str) or entry["target"] not in KEY_TO_DIR:
        raise ValueError(f"target không hợp lệ: {entry.get('target')!r}")
    if not isinstance(entry.get("kind"), str) or entry["kind"] not in {"classifier", "detector", "volume"}:
        raise ValueError(f"kind không hỗ trợ: {entry.get('kind')!r}")
    if not isinstance(entry.get("modality"), str) or not entry["modality"].strip():
        raise ValueError("modality phải là giá trị cụ thể")


def _get_cancers_dir() -> Path:
    """Lay duong den models/pretrained/cancers/, hoat dong dung ca khi chay tu exe."""
    if getattr(sys, "frozen", False):
        base_dir = Path(os.path.dirname(sys.executable))
        internal_dir = base_dir / "_internal"
        if (internal_dir / "models" / "pretrained" / "cancers").is_dir():
            return internal_dir / "models" / "pretrained" / "cancers"
        if (base_dir / "models" / "pretrained" / "cancers").is_dir():
            return base_dir / "models" / "pretrained" / "cancers"
    return PROJECT_ROOT / "models/pretrained/cancers"


CANCERS_DIR = _get_cancers_dir()


def get_model_catalog_path() -> Path:
    """Return the configured catalog path, defaulting to the tracked empty catalog."""
    configured = os.environ.get("ONCOVISION_MODEL_CATALOG", "").strip()
    if not configured:
        return PROJECT_ROOT / "models" / "model_catalog.json"
    path = Path(configured).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


# Labels COCO generic — nếu detector có >= 5 labels này, đánh dấu là không hợp lệ
_COCO_GENERIC_LABELS = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
}

# Các labels y khoa hợp lệ (minimal set)
_MEDICAL_LABEL_PATTERNS = {
    "tumor", "lesion", "mass", "nodule", "cyst", "calcification", "malignant", "benign",
    "carcinoma", "glioma", "meningioma", "pituitary", "abnormal", "dysplasia", "ulcer",
    "polyp", "adenoma", "fibroadenoma", "thyroid", "nodule_thyroid", "thyroid_nodule",
}


def _is_medical_detector(model_labels: list[str]) -> tuple[bool, str]:
    """Kiểm tra detector có labels y khoa hợp lệ hay không.

    Trả về (is_medical, reason).
    """
    if not model_labels:
        return False, "không có labels"

    # YOLO names có thể trả về dict {int: str} — chuyển sang list[str]
    if model_labels and isinstance(next(iter(model_labels), None), int):
        # model_labels là dict-like với keys là int
        model_labels = [str(label) for label in model_labels]
    labels_lower = [str(label).lower().strip() for label in model_labels]

    # Đếm số labels COCO generic
    coco_count = sum(1 for label in labels_lower if label in _COCO_GENERIC_LABELS)
    if coco_count >= 5:
        return False, f"dùng COCO generic ({coco_count}/{len(labels_lower)} labels không liên quan y khoa)"

    # Kiểm tra có ít nhất 1 label y khoa
    medical_count = 0
    for label in labels_lower:
        for pattern in _MEDICAL_LABEL_PATTERNS:
            if pattern in label:
                medical_count += 1
                break
    # Nếu không có label y khoa nào và có nhiều label (>10), có thể là generic
    if medical_count == 0 and len(labels_lower) > 10:
        return False, f"không có labels y khoa ({len(labels_lower)} labels tổng quát)"

    return True, ""

KEY_TO_DIR = {target.key: target.key for target in COMMON_CANCER_TARGETS}

_KIND_BY_SUFFIX = {
    ".pt2": "torch-export",
    ".pt": "torch-state",
    ".pth": "torch-state",
    ".onnx": "onnx",
    ".bin": "hf-transformers",
    ".safetensors": "safetensors",
    ".ckpt": "ckpt",
    ".keras": "keras",
}


def _detect_kind(files: list[Path]) -> str:
    kinds = [_KIND_BY_SUFFIX[p.suffix.lower()] for p in files if p.suffix.lower() in _KIND_BY_SUFFIX]
    for preferred in ("torch-export", "torch-state", "onnx", "hf-transformers", "safetensors", "ckpt", "keras"):
        if preferred in kinds:
            return preferred
    return "unknown"


def _first_file(directory: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return directory / names[0]


def _volume_manifest_names(target: str | None, model_path: Path | None = None) -> tuple[str, ...]:
    if model_path is not None:
        return (model_path.with_suffix(".json").name,)
    if target:
        return (f"{target.strip().lower()}_volume_model.json", "volume_model.json", "volume.json")
    return ("volume.json", "volume_model.json")


_PROBE_CACHE: dict[tuple[str, str, int, int, tuple[str, ...] | None, str | None], tuple[bool, str]] = {}

# Cache cho detector validation warnings — chỉ log 1 lần mỗi file
_DETECTOR_WARNING_LOGGED: set[str] = set()
_FILE_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def _short(exc: object) -> str:
    return " ".join(str(exc).split())[:200]


def _file_sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _FILE_SHA_CACHE.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    value = digest.hexdigest()
    _FILE_SHA_CACHE[key] = value
    return value


def _normalized_labels(labels: list[str] | tuple[str, ...] | None) -> tuple[str, ...] | None:
    if labels is None:
        return None
    return tuple(str(label).strip().casefold() for label in labels)


def _labels_match(actual: object, expected: tuple[str, ...] | None) -> bool:
    if expected is None:
        return True
    if not isinstance(actual, (list, tuple)):
        return False
    return _normalized_labels(tuple(str(label) for label in actual)) == expected


def probe_runtime_capability(
    path: str | Path,
    kind: str,
    *,
    expected_labels: list[str] | tuple[str, ...] | None = None,
    target: str | None = None,
) -> tuple[bool, str]:
    """Kiểm tra file có nạp được runtime thật không; trả (ok, lý do).

    Checkpoint PyTorch có thể chứa pickle không an toàn. Caller phải kiểm tra
    `is_catalogued_model()` trước khi gọi hàm này với file không tin cậy.
    """
    source = Path(path)
    if DEMO_MODE:
        if source.is_file():
            return True, "demo mode — không nạp trọng số thật"
        return False, f"file không tồn tại ({source})"
    try:
        stat = source.stat()
    except OSError as exc:
        return False, f"không đọc được file ({exc})"
    expected = _normalized_labels(expected_labels)
    normalized_target = target.strip().lower() if target else None
    key = (kind, str(source), stat.st_mtime_ns, stat.st_size, expected, normalized_target)
    cached = _PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    if kind == "classifier":
        try:
            from medical.classifier import (
                UltralyticsClassifierModel,
                load_medical_classifier,
            )
            from medical.cnn_classifier import (
                is_cnn_classifier_path,
                load_cnn_classifier,
            )

            # Thử load_medical_classifier trước (xử lý cả Ultralytics YOLO
            # classification format và CNN classifier format của OncoVision).
            # Nếu thất bại, fall back sang is_cnn_classifier_path/load_cnn_classifier.
            loaded = None
            try:
                loaded = load_medical_classifier(source)
            except Exception:
                pass

            if loaded is None:
                if is_cnn_classifier_path(source):
                    loaded = load_cnn_classifier(source, use_cache=False)
                else:
                    # Kiểm tra checkpoint thiếu key gì để báo lỗi chi tiết
                    try:
                        import torch

                        cp = torch.load(source, map_location="cpu", weights_only=True)
                        if isinstance(cp, dict):
                            required = {"model_state_dict", "class_labels", "num_classes"}
                            missing = sorted(required - set(cp.keys()))
                            if missing:
                                raise RuntimeError(
                                    f"Checkpoint thiếu {', '.join(missing)}, không thể nạp runtime"
                                )
                    except RuntimeError:
                        raise
                    except Exception:
                        pass
                    raise RuntimeError("Checkpoint không thể nạp được runtime")

            if isinstance(loaded, UltralyticsClassifierModel):
                import numpy as np

                loaded.predict(np.zeros((320, 320, 3), dtype=np.uint8), top_k=1)

            if not _labels_match(getattr(loaded, "class_labels", None), expected):
                result = (False, "nhãn classifier không khớp active catalog")
                _PROBE_CACHE[key] = result
                return result
        except Exception as exc:
            return False, f"không nạp được classifier ({_short(exc)})"
        result = (True, "")
    elif kind == "detector":
        try:
            from ultralytics import YOLO

            model = YOLO(str(source))
        except Exception as exc:
            result = (False, f"không nạp được YOLO ({type(exc).__name__}: {_short(exc)})")
        else:
            task = getattr(model, "task", None)
            if task not in {"detect", "segment"}:
                result = (False, f"task={task!r}, cần detect hoặc segment")
            else:
                # Kiểm tra labels có phải y khoa không
                model_labels = getattr(getattr(model, "names", None), "names", list(getattr(model, "names", {}) or {}))
                if isinstance(model_labels, dict):
                    model_labels = list(model_labels.values())
                if not _labels_match(model_labels, expected):
                    result = (False, "nhãn detector không khớp active catalog")
                    _PROBE_CACHE[key] = result
                    return result
                is_medical, medical_reason = _is_medical_detector(model_labels)
                if not is_medical:
                    result = (False, f"detector không phải y khoa ({medical_reason})")
                    source_str = str(source)
                    if source_str not in _DETECTOR_WARNING_LOGGED:
                        logger.warning("Detector %s không hợp lệ: %s", source, medical_reason)
                        _DETECTOR_WARNING_LOGGED.add(source_str)
                    _PROBE_CACHE[key] = result
                    return result
                # Nạp được chưa đủ: state_dict lạ vẫn load được nhưng predict mới vỡ
                try:
                    import numpy as np

                    model.predict(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=320, verbose=False)
                except Exception as exc:
                    result = (False, f"không predict được ({type(exc).__name__}: {_short(exc)})")
                else:
                    result = (True, "")
    elif kind in ("volume", "volume_model"):
        try:
            from medical.volume_inference import VolumeModelManifest, load_volume_model

            load_volume_model(source)
            # Pair the manifest with the checkpoint basename; sibling metadata may describe another model.
            manifest_names = _volume_manifest_names(normalized_target, source)
            manifest_path = None
            for name in manifest_names:
                candidate = source.parent / name
                if candidate.is_file():
                    manifest_path = candidate
                    break
            if manifest_path is None:
                result = (False, "không tìm thấy volume.json manifest")
            else:
                VolumeModelManifest.load(manifest_path)
        except Exception as exc:
            result = (False, f"không nạp được model 3D hoặc manifest ({type(exc).__name__}: {_short(exc)})")
        else:
            result = (True, "")
    else:
        result = (False, f"kind không hỗ trợ: {kind}")
    _PROBE_CACHE[key] = result
    return result


def _any_probe(paths: list[Path], kind: str, *, target: str, base: Path) -> tuple[bool, str]:
    reason = ""
    for candidate in paths:
        target_directory = (base / target).resolve(strict=False)
        modality = None if candidate.parent.resolve(strict=False) == target_directory else candidate.parent.name
        entry = catalogued_model_entry(candidate, target, kind, modality, base=base)
        if entry is None:
            continue
        ok, reason = probe_runtime_capability(
            candidate, kind, expected_labels=entry["labels"], target=target
        )
        if ok:
            return True, ""
    return False, reason


def modality_key(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.strip().lower().replace("/", "_").replace("-", "_").replace(" ", "_")
    aliases = {
        # Não
        "mri_não": "mri", "ct_sọ_não": "ct", "pet_ct_não": "pet_ct",
        # Vú
        "mammogram": "mammogram", "siêu_âm_vú": "ultrasound", "mri_vú": "mri",
        # Dạ dày
        "nội_soi": "endoscopy", "ct_đạ_đày": "ct", "mri_đạ_đày": "mri", "pet_ct": "pet_ct",
        # Đại trực tràng
        "nội_soi_đại_tràng": "endoscopy", "ct_đại_trực_tràng": "ct", "mri_trực_tràng": "mri",
        # Tuyến tiền liệt
        "mri_tuyến_tiền_liệt": "mri", "siêu_âm_tuyến_tiền_liệt": "ultrasound",
        # Cổ tử cung
        "ảnh_soi_cổ_tử_cung": "colposcopy", "soi_cổ_tử_cung": "colposcopy",
        "ct_cổ_tử_cung": "ct", "mri_cổ_tử_cung": "mri",
        # Thận
        "ct_thận": "ct", "mri_thận": "mri", "siêu_âm_thận": "ultrasound", "pet_ct_thận": "pet_ct",
        # Tụy
        "ct_tụy": "ct", "mri_tụy": "mri", "pet_ct_tụy": "pet_ct",
        # Tuyến giáp
        "siêu_âm_tuyến_giáp": "ultrasound", "ct_tuyến_giáp": "ct", "mri_tuyến_giáp": "mri",
        # Phổi
        "x_quang_ngực": "xray",
        # Chung
        "siêu_âm": "ultrasound", "siêu_âm_gan": "ultrasound",
        "colonoscopy": "endoscopy", "colon": "endoscopy",
        "histopathology": "histopathology", "histology": "histopathology",
    }
    if normalized in aliases:
        return aliases[normalized]
    for prefix, canonical in (("mri", "mri"), ("ct", "ct"), ("siêu_âm", "ultrasound"), ("pet_ct", "pet_ct")):
        if normalized.startswith(prefix):
            return canonical
    return normalized


def target_model_paths(key: str, base: Path | None = None, modality: str | None = None) -> dict[str, Path]:
    """Tra duong dan model, khoa theo modality khi modality da duoc biet.

    Neu modality khong duoc chi dinh, tra ve organ root directory.
    Neu base la None, tu dong phat hien (hoat dong dung khi chay tu exe).
    """
    if base is None:
        base = CANCERS_DIR
    normalized = key.strip().lower()
    target_directory = Path(base) / KEY_TO_DIR.get(normalized, normalized)
    modality_dir_key = modality_key(modality)
    modality_directory = target_directory / modality_dir_key if modality_dir_key else None
    
    # Neu modality duoc chi dinh, chi tim trong modality subdirectory do
    if modality_dir_key and modality_directory is not None:
        # Chi tra ve modality directory neu no ton tai, nguoc lai tra ve modality directory (khong ton tai)
        if modality_directory.exists():
            directory = modality_directory
            return _build_model_paths(directory, normalized, target_directory, allow_fallback=False)
        else:
            # Modality khong ton tai - tra ve modality directory (khong ton tai), KHONG fallback ve root
            return _build_model_paths(modality_directory, normalized, target_directory, allow_fallback=False)
    
    # Neu modality khong chi dinh, tra ve organ root directory
    return _build_model_paths(target_directory, normalized, target_directory, allow_fallback=True)


def _build_model_paths(directory: Path, normalized: str, target_directory: Path, allow_fallback: bool = False) -> dict[str, Path]:
    """Xay dung dict cac duong dan model tu mot directory cho truoc."""
    classifier_path = directory / "classifier.pt"
    if not classifier_path.is_file() and allow_fallback:
        # Check root target directory for fallback (only when modality not explicitly specified)
        if (target_directory / "classifier.pt").is_file():
            classifier_path = target_directory / "classifier.pt"
        elif (target_directory / f"{normalized}_classifier.pt").is_file():
            classifier_path = target_directory / f"{normalized}_classifier.pt"
        else:
            # Check for wrapped models
            wrapped_files = list(directory.glob("*_wrapped.pt"))
            if not wrapped_files:
                wrapped_files = list(target_directory.glob("*_wrapped.pt"))
            if not wrapped_files:
                wrapped_files = list(target_directory.glob(f"{normalized}_*.pt"))
            if wrapped_files:
                classifier_path = wrapped_files[0]
    
    volume_model_path = _first_file(
        directory,
        (
            "volume.pt2",
            "volume_model.pt2",
            f"{normalized}_volume_model.pt2",
            "volume.pt",
            "volume_model.pt",
            f"{normalized}_volume_model.pt",
        ),
    )
    return {
        "directory": directory,
        "classifier": classifier_path,
        "detector": _first_file(
            directory, ("detector.pt", f"{normalized}_detector.pt", "detector.onnx", f"{normalized}_detector.onnx")
        ),
        "volume_model": volume_model_path,
        "volume_manifest": _first_file(directory, _volume_manifest_names(normalized, volume_model_path)),
        "clinical_validation": directory / "clinical_validation.json",
    }


def validate_model_catalog_entry(entry: object) -> None:
    if DEMO_MODE:
        entry = _demo_entry_defaults(entry if isinstance(entry, dict) else {})
        _validate_demo_entry(entry)
        return
    if not isinstance(entry, dict):
        raise TypeError("mỗi entry phải là object JSON")
    required = (
        "target", "kind", "modality", "repo", "file", "sha256", "license", "license_evidence", "labels", "evaluation"
    )
    missing = [name for name in required if name not in entry or entry[name] in (None, "")]
    if missing:
        raise ValueError("thiếu metadata bắt buộc: " + ", ".join(missing))
    if not isinstance(entry["target"], str) or entry["target"] not in KEY_TO_DIR:
        raise ValueError(f"target không hợp lệ: {entry['target']!r}")
    target_config = next(target for target in COMMON_CANCER_TARGETS if target.key == entry["target"])
    if not isinstance(entry["kind"], str) or entry["kind"] not in {"classifier", "detector", "volume"}:
        raise ValueError(f"kind không hỗ trợ: {entry['kind']!r}")
    if not isinstance(entry["modality"], str) or not entry["modality"].strip():
        raise ValueError("modality phải là giá trị cụ thể")
    if modality_key(entry["modality"]) is None:
        raise ValueError(f"modality không được hỗ trợ: {entry['modality']!r}")
    supported_modalities = {modality_key(value) for value in target_config.modalities}
    if modality_key(entry["modality"]) not in supported_modalities:
        raise ValueError(f"modality {entry['modality']!r} không nằm trong allow-list của {entry['target']}")
    if not isinstance(entry["repo"], str) or not entry["repo"].strip():
        raise ValueError("repo phải là chuỗi nguồn không rỗng")
    if not isinstance(entry["file"], str) or not entry["file"].strip():
        raise ValueError("file phải là đường dẫn nguồn không rỗng")
    suffix = Path(entry["file"]).suffix.lower()
    allowed_suffixes = {".pt", ".pt2"} if entry["kind"] == "volume" else ({".pt"} if entry["kind"] == "classifier" else {".pt", ".onnx"})
    if suffix not in allowed_suffixes:
        raise ValueError(f"định dạng checkpoint không được hỗ trợ cho {entry['kind']}: {suffix or '(không có)'}")
    if not isinstance(entry["license"], str) or entry["license"].strip().lower() in {
        "unknown", "unverified", "unspecified", "n/a",
    }:
        raise ValueError("license phải được xác minh trước khi thêm model")
    if not isinstance(entry["license_evidence"], str) or not entry["license_evidence"].startswith("https://"):
        raise ValueError("license_evidence phải là URL HTTPS tới nguồn license/model card")
    if not isinstance(entry["sha256"], str) or not re.fullmatch(r"[0-9a-fA-F]{64}", entry["sha256"]):
        raise ValueError("sha256 phải gồm 64 ký tự hex")
    if not isinstance(entry["labels"], list) or not entry["labels"] or not all(
        isinstance(label, str) and label.strip() for label in entry["labels"]
    ):
        raise ValueError("labels phải là danh sách nhãn đã xác minh")
    evaluation = entry["evaluation"]
    if not isinstance(evaluation, dict):
        raise TypeError("evaluation phải là object")
    if (
        not isinstance(evaluation.get("dataset"), str)
        or not evaluation["dataset"].strip()
        or evaluation.get("modality") != entry["modality"]
        or evaluation.get("patient_split") is not True
        or not isinstance(evaluation.get("metrics"), dict)
        or not evaluation["metrics"]
        or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            for value in evaluation["metrics"].values()
        )
        or not isinstance(evaluation.get("report_sha256"), str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", evaluation["report_sha256"])
        or not isinstance(evaluation.get("report_url"), str)
        or not evaluation["report_url"].startswith("https://")
    ):
        raise ValueError(
            "evaluation cần dataset, modality khớp, patient_split=true, metrics số, report_sha256 và report_url HTTPS"
        )


def catalogued_model_entry(
    path: str | Path,
    target: str,
    kind: str,
    modality: str | None,
    *,
    base: Path | None = None,
    catalog_path: Path | None = None,
) -> dict | None:
    """Trả active entry khi path/slot, metadata và SHA256 đều khớp."""
    source = Path(path)
    catalog_path = catalog_path or get_model_catalog_path()
    base = base or CANCERS_DIR
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        if not isinstance(catalog, dict):
            return None
        entries = catalog.get("entries", [])
        if not isinstance(entries, list):
            return None
        for entry in entries:
            if DEMO_MODE:
                try:
                    _validate_demo_entry(entry)
                except (TypeError, ValueError):
                    continue
                if (
                    entry["target"] != target
                    or entry["kind"] != kind
                    or modality_key(entry["modality"]) != modality_key(modality)
                ):
                    continue
                expected = target_model_paths(target, base=base, modality=entry["modality"])[_KIND_PATH_KEY[kind]]
                suffix = Path(entry.get("file", "")).suffix.lower()
                if suffix and expected.suffix.lower() != suffix:
                    expected = expected.with_suffix(suffix)
                if source.resolve(strict=False) != expected.resolve(strict=False):
                    continue
                return dict(entry)
            validate_model_catalog_entry(entry)
            if (
                entry["target"] != target
                or entry["kind"] != kind
                or modality_key(entry["modality"]) != modality_key(modality)
            ):
                continue
            expected = target_model_paths(target, base=base, modality=entry["modality"])[_KIND_PATH_KEY[kind]]
            suffix = Path(entry["file"]).suffix.lower()
            if suffix and expected.suffix.lower() != suffix:
                expected = expected.with_suffix(suffix)
            if source.resolve(strict=False) != expected.resolve(strict=False):
                continue
            digest = _file_sha256(source)
            if digest == entry["sha256"].lower():
                return dict(entry)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    return None


def is_catalogued_model(
    path: str | Path,
    target: str,
    kind: str,
    modality: str | None,
    *,
    base: Path | None = None,
    catalog_path: Path | None = None,
) -> bool:
    """Chỉ cho probe checkpoint có entry đủ điều kiện và hash trùng catalog."""
    return catalogued_model_entry(
        path,
        target,
        kind,
        modality,
        base=base,
        catalog_path=catalog_path,
    ) is not None


def find_cancer_model(key: str, base: Path = CANCERS_DIR) -> dict:
    """Trả capability có mặt theo hợp đồng classifier/detector/volume."""
    normalized = key.strip().lower()
    paths = target_model_paths(normalized, base)
    d = paths["directory"]
    if normalized not in KEY_TO_DIR:
        return {"key": normalized, "dir": str(d), "kind": "missing", "files": [], "artifact_ready": False,
                "runtime_ready": False, "classification_ready": False, "localization_ready": False,
                "volume_ready": False, "clinical_validation_ready": False, "note": "Nhóm ung thư không có trong catalog."}
    if not d.is_dir():
        return {"key": normalized, "dir": str(d), "kind": "missing", "files": [], "artifact_ready": False,
                "runtime_ready": False, "classification_ready": False, "localization_ready": False,
                "volume_ready": False, "clinical_validation_ready": False, "note": "Chưa có thư mục model cho nhóm này."}
    # Collect all model files in the selected modality directory only
    files = [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in _KIND_BY_SUFFIX]
    # Classifier candidates: check root, modality subdirs, and target_directory
    classifier_candidates = [p for p in files if p.name in {"classifier.pt", f"{normalized}_classifier.pt"}]
    # Also check for wrapped models (any *_wrapped.pt)
    if not classifier_candidates:
        classifier_candidates = [p for p in files if p.name.endswith("_wrapped.pt") and "classifier" in p.name]
    if not classifier_candidates:
        classifier_candidates = [p for p in files if p.name.endswith("_wrapped.pt")]
    # Also check for models with group name prefix (e.g., liver_swin.pt, thyroid_tn.pt)
    if not classifier_candidates:
        classifier_candidates = [p for p in files if p.name.startswith(f"{normalized}_") and p.suffix == ".pt"]
    classifier_candidates = [
        path for path in classifier_candidates
        if is_catalogued_model(
            path,
            normalized,
            "classifier",
            modality_key(path.parent.name) if path.parent != d else None,
            base=base,
        )
    ]
    detector_candidates = [
        p
        for p in files
        if p.name in {"detector.pt", f"{normalized}_detector.pt", "detector.onnx", f"{normalized}_detector.onnx"}
    ]
    detector_candidates = [
        path for path in detector_candidates
        if is_catalogued_model(
            path,
            normalized,
            "detector",
            modality_key(path.parent.name) if path.parent != d else None,
            base=base,
        )
    ]
    classification_ready, classification_reason = _any_probe(
        classifier_candidates, "classifier", target=normalized, base=base
    )
    localization_ready, detector_reason = _any_probe(
        detector_candidates, "detector", target=normalized, base=base
    )
    volume_candidates = [
        path
        for path in files
        if path.name
        in {
            "volume.pt2",
            "volume_model.pt2",
            f"{normalized}_volume_model.pt2",
            "volume.pt",
            "volume_model.pt",
            f"{normalized}_volume_model.pt",
        }
        and any((path.parent / name).is_file() for name in ("volume.json", "volume_model.json", f"{normalized}_volume_model.json"))
    ]
    volume_candidates = [
        path
        for path in volume_candidates
        if is_catalogued_model(
            path,
            normalized,
            "volume",
            modality_key(path.parent.name) if path.parent != d else None,
            base=base,
        )
    ]
    volume_ready, volume_reason = _any_probe(volume_candidates, "volume", target=normalized, base=base)
    artifact_ready = bool(files)
    kind = _detect_kind(files) if files else "empty"
    rel = sorted(str(p.relative_to(d)) for p in files)
    runtime_ready = classification_ready or localization_ready or volume_ready
    note = "Đã có model trong catalog đủ điều kiện và nạp được runtime." if runtime_ready else "Chưa có checkpoint đủ điều kiện trong catalog để nạp runtime."
    problems = []
    if classifier_candidates and not classification_ready:
        problems.append(f"classifier.pt không chạy được runtime ({classification_reason})")
    if detector_candidates and not localization_ready:
        problems.append(f"detector.pt không chạy được runtime ({detector_reason})")
    if volume_candidates and not volume_ready:
        problems.append(f"{volume_candidates[0].name} không chạy được runtime ({volume_reason})")
    if problems:
        note = f"{note} Lưu ý: {'; '.join(problems)}."
    for candidate in classifier_candidates + detector_candidates:
        source = candidate.with_suffix(".source.json")
        if not source.is_file():
            continue
        try:
            repo = json.loads(source.read_text(encoding="utf-8")).get("repo", "?")
        except (OSError, json.JSONDecodeError):
            continue
        note = f"{note} Nguồn {candidate.name}: {repo}."
    clinical_ready = False
    if runtime_ready:
        from medical.clinical_validation import clinical_validation_status

        for candidate, candidate_kind in (
            *((candidate, "classifier") for candidate in classifier_candidates),
            *((candidate, "detector") for candidate in detector_candidates),
            *((candidate, "volume") for candidate in volume_candidates),
        ):
            modality = None if candidate.parent.resolve(strict=False) == d.resolve(strict=False) else candidate.parent.name
            entry = catalogued_model_entry(candidate, normalized, candidate_kind, modality, base=base)
            if entry is None:
                continue
            if not probe_runtime_capability(
                candidate, candidate_kind, expected_labels=entry["labels"], target=normalized
            )[0]:
                continue
            report_path = candidate.parent / "clinical_validation.json"
            if clinical_validation_status(report_path, candidate)[0]:
                clinical_ready = True
                break
    if files and not (classifier_candidates or detector_candidates or volume_candidates):
        note += " Artifact local chưa được nạp vì thiếu entry catalog đủ metadata hoặc hash không khớp."
    return {
        "key": normalized,
        "dir": str(d),
        "kind": kind,
        "files": rel,
        "artifact_ready": artifact_ready,
        "runtime_ready": runtime_ready,
        "classification_ready": classification_ready,
        "localization_ready": localization_ready,
        "volume_ready": volume_ready,
        "clinical_validation_ready": clinical_ready,
        "modality_directories": sorted(path.name for path in d.iterdir() if path.is_dir()),
        "note": note,
    }


def list_cancer_models(base: Path = CANCERS_DIR) -> list[dict]:
    return [find_cancer_model(key, base) for key in KEY_TO_DIR]


if __name__ == "__main__":
    for m in list_cancer_models():
        print(f"- {m['key']}: {m['kind']} ({len(m['files'])} files)")
