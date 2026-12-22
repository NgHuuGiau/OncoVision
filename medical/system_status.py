from __future__ import annotations

import contextlib
import io
import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from medical.cancer_catalog import COMMON_CANCER_TARGETS
from medical.cancer_model_registry import (
    catalogued_model_entry,
    is_catalogued_model,
    modality_key,
    probe_runtime_capability,
    target_model_paths,
)
from medical.clinical_validation import clinical_validation_status
from medical.model_policy import resolve_medical_runtime_model_path
from medical.pipeline import build_default_medical_analyzer_config
from medical.status_helpers import count_files
from medical.validator import _canonical_modality
from medical.volume_inference import TorchVolumeRuntime

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MedicalSystemStatus:
    configured_model_path: Path
    resolved_model_path: Path | None
    allow_fallback_model: bool
    using_fallback_model: bool
    model_ready: bool
    model_message: str
    report_files: int
    normalized_files: int
    overlay_files: int
    export_files: int
    case_db_path: Path
    case_count: int
    screening_targets: tuple[tuple[str, bool], ...]
    analyzed_cancers: tuple[str, ...]
    analyzed_modalities: tuple[str, ...]
    classification_ready: bool = False
    localization_ready: bool = False
    volume_ready: bool = False
    clinical_validation_ready: bool = False
    all_targets_ready: bool = False
    target_capabilities: dict[str, dict[str, bool]] = field(default_factory=dict)
    # Per-modality capabilities: {target_key: {modality_canonical: {capability: bool}}}
    modality_capabilities: dict[str, dict[str, dict[str, bool]]] = field(default_factory=dict)


def _count_cases(case_db_path: Path) -> int:
    if not case_db_path.exists():
        return 0
    try:
        conn = sqlite3.connect(case_db_path)
        try:
            row = conn.execute("SELECT COUNT(*) FROM medical_cases").fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return 0


def _ready_modalities(modality_capabilities: dict[str, dict[str, dict[str, bool]]]) -> tuple[str, ...]:
    ready_modalities = []
    for target in COMMON_CANCER_TARGETS:
        target_capabilities = modality_capabilities.get(target.key, {})
        for modality in target.modalities:
            canonical = _canonical_modality(modality)
            if canonical and target_capabilities.get(canonical, {}).get("runtime_ready", False):
                ready_modalities.append(modality)
    return tuple(dict.fromkeys(ready_modalities))


class _suppress_model_probe_logs:
    """Context manager để suppress log warnings khi kiểm tra model trong status check.

    Khi get_medical_system_status() kiểm tra models, nó không cần thấy
    các warning về torch.export.load thất bại hay detector không hợp lệ —
    chỉ cần biết ready hay không ready.
    """
    def __enter__(self):
        self._volume_logger = logging.getLogger("medical.volume_inference")
        self._registry_logger = logging.getLogger("medical.cancer_model_registry")
        self._prev_volume = self._volume_logger.level
        self._prev_registry = self._registry_logger.level
        self._volume_logger.setLevel(logging.ERROR)
        self._registry_logger.setLevel(logging.ERROR)
        # torch.export in thông báo lỗi trực tiếp ra stderr; chỉ cần biết ready/not ready.
        self._stderr_redirect = contextlib.redirect_stderr(io.StringIO())
        self._stderr_redirect.__enter__()
        return self

    def __exit__(self, *args):
        self._stderr_redirect.__exit__(*args)
        self._volume_logger.setLevel(self._prev_volume)
        self._registry_logger.setLevel(self._prev_registry)


# Alias cho backward compatibility
_suppress_volume_load_logs = _suppress_model_probe_logs


def get_medical_system_status() -> MedicalSystemStatus:
    config = build_default_medical_analyzer_config()
    report_dir = Path(config.working_dir) / "reports"
    normalized_dir = Path(config.working_dir) / "normalized_images"
    overlay_dir = Path(config.working_dir) / "processed_images"
    export_dir = Path(config.working_dir) / "exports"
    case_db_path = Path(config.working_dir).parent / "onco.db"

    try:
        resolved_model_path = resolve_medical_runtime_model_path(config)
        resolved_model_abs = resolved_model_path.resolve(strict=False)
        configured_model_abs = config.model_path.resolve(strict=False)
        fallback_model_abs = (
            Path(config.fallback_model_path).resolve(strict=False)
            if config.allow_fallback_model and config.fallback_model_path is not None
            else None
        )
        using_fallback_model = fallback_model_abs is not None and resolved_model_abs == fallback_model_abs
        model_ready = True
        if resolved_model_abs == configured_model_abs:
            model_message = f"Sẵn sàng với model: {resolved_model_path}"
        elif using_fallback_model:
            model_message = f"Đang dùng model dự phòng: {resolved_model_path}"
        else:
            model_message = f"Đang dùng model y khoa: {resolved_model_path}"
    except Exception as exc:
        resolved_model_path = None
        using_fallback_model = False
        brain_model_path = Path(config.brain_model_path) if config.brain_model_path else None
        if brain_model_path is not None and brain_model_path.is_file():
            resolved_model_path = brain_model_path
            model_ready = True
            model_message = f"Chỉ phân tích ảnh vùng não bằng model: {brain_model_path.name}"
        else:
            model_ready = False
            model_message = str(exc)

    target_root = Path(getattr(config, "target_model_root", "models/pretrained/cancers"))
    target_capabilities: dict[str, dict[str, bool]] = {}
    modality_capabilities: dict[str, dict[str, dict[str, bool]]] = {}
    verified_target_model_paths: dict[str, list[Path]] = {}
    target_messages: list[str] = []
    for target in COMMON_CANCER_TARGETS:
        candidates = [target_model_paths(target.key, target_root)]
        candidates.extend(target_model_paths(target.key, target_root, modality) for modality in target.modalities)
        unique_candidates = {str(paths["directory"]): paths for paths in candidates}
        paths = next(iter(unique_candidates.values()))
        if target.key == "brain":
            legacy_paths = {
                "classifier": getattr(config, "brain_model_path", None) or resolved_model_path,
                "detector": getattr(config, "yolo_model_path", None),
                "volume_model": getattr(config, "volume_model_path", None),
                "volume_manifest": getattr(config, "volume_manifest_path", None),
                "clinical_validation": getattr(config, "clinical_validation_report_path", None),
            }
            for name, candidate in legacy_paths.items():
                if not paths[name].is_file() and candidate is not None:
                    paths[name] = Path(candidate)

        candidate_paths = list(unique_candidates.values())
        if paths not in candidate_paths:
            candidate_paths.append(paths)
        classification = False
        localization = False
        organ_root_ready = False
        modality_slot_ready = False
        verified_model_paths: list[Path] = []
        with _suppress_model_probe_logs():
            for index, item in enumerate(candidate_paths):
                candidate_modality = (
                    None
                    if Path(item["directory"]).resolve(strict=False)
                    == (target_root / target.key).resolve(strict=False)
                    else Path(item["directory"]).name
                )
                for name in ("classifier", "detector"):
                    path = item[name]
                    if not path.is_file():
                        continue
                    catalog_entry = catalogued_model_entry(
                        path, target.key, name, candidate_modality, base=target_root
                    )
                    if catalog_entry is None:
                        target_messages.append(f"{target.label}: {path.name} chưa có entry catalog/hash hợp lệ; không nạp.")
                        continue
                    ok, reason = probe_runtime_capability(path, name, expected_labels=catalog_entry["labels"])
                    if ok:
                        verified_model_paths.append(path)
                        if name == "classifier":
                            classification = True
                        else:
                            localization = True
                        if index == 0:
                            organ_root_ready = True
                        else:
                            modality_slot_ready = True
                    elif reason:
                        target_messages.append(f"{target.label}: {path.name} không chạy được runtime ({reason})")
        # Model đặt ở cấp cơ quan không được runtime dùng khi ảnh xác định được modality
        # (trừ não: có fallback legacy theo config — xem pipeline._target_paths).
        if organ_root_ready and not modality_slot_ready and target.key != "brain" and target.modalities:
            target_messages.append(
                f"{target.label}: model đang ở cấp cơ quan; ảnh có modality sẽ không dùng tới "
                f"(runtime tìm trong {target.key}/<modality>/, vd {target.key}/{modality_key(target.modalities[0])}/) — "
                "người vận hành cần tự đặt checkpoint vào đúng thư mục modality và hoàn tất admission."
            )
        volume = False
        volume_errors: list[str] = []
        for item in candidate_paths:
            if not (item["volume_model"].is_file() and item["volume_manifest"].is_file()):
                continue
            candidate_modality = (
                None
                if Path(item["directory"]).resolve(strict=False)
                == (target_root / target.key).resolve(strict=False)
                else Path(item["directory"]).name
            )
            if not is_catalogued_model(
                item["volume_model"], target.key, "volume", candidate_modality, base=target_root
            ):
                target_messages.append(
                    f"{target.label}: volume model chưa có admission catalog/hash hỗ trợ; không nạp."
                )
                continue
            # Suppress volume load warnings during status check — chỉ cần biết ready/không ready
            with _suppress_volume_load_logs():
                try:
                    runtime = TorchVolumeRuntime(item["volume_model"], item["volume_manifest"], device="cpu")
                    if runtime.manifest.target == target.key:
                        volume = True
                        verified_model_paths.append(item["volume_model"])
                        break
                except Exception as exc:
                    volume_errors.append(f"{target.label}: model 3D không hợp lệ ({exc})")
        # Only report volume errors if no valid volume model was found
        if not volume and volume_errors:
            target_messages.extend(volume_errors)

        clinical = False
        for item in candidate_paths:
            for validation_model in (item["volume_model"], item["classifier"], item["detector"]):
                if not validation_model.is_file():
                    continue
                if validation_model not in verified_model_paths:
                    continue
                clinical, _ = clinical_validation_status(item["clinical_validation"], validation_model)
                if clinical:
                    break
            if clinical:
                break
        target_capabilities[target.key] = {
            "runtime_ready": classification or localization or volume,
            "classification_ready": classification,
            "localization_ready": localization,
            "volume_ready": volume,
            "clinical_validation_ready": clinical,
        }
        
        # Compute per-modality capabilities
        modality_caps = {}
        for modality in target.modalities:
            modality_canonical = _canonical_modality(modality)
            if modality_canonical is None:
                continue
            paths = target_model_paths(target.key, target_root, modality)
            
            mod_classification = False
            mod_localization = False
            mod_volume = False
            mod_clinical = False
            
            with _suppress_model_probe_logs():
                classifier_entry = catalogued_model_entry(
                    paths["classifier"], target.key, "classifier", modality, base=target_root
                )
                if paths["classifier"].is_file() and classifier_entry is not None:
                    ok, _ = probe_runtime_capability(
                        paths["classifier"], "classifier", expected_labels=classifier_entry["labels"]
                    )
                    if ok:
                        mod_classification = True
                detector_entry = catalogued_model_entry(
                    paths["detector"], target.key, "detector", modality, base=target_root
                )
                if paths["detector"].is_file() and detector_entry is not None:
                    ok, _ = probe_runtime_capability(
                        paths["detector"], "detector", expected_labels=detector_entry["labels"]
                    )
                    if ok:
                        mod_localization = True
            
            if (
                paths["volume_model"].is_file()
                and paths["volume_manifest"].is_file()
                and is_catalogued_model(
                    paths["volume_model"], target.key, "volume", modality, base=target_root
                )
            ):
                with _suppress_volume_load_logs():
                    try:
                        runtime = TorchVolumeRuntime(paths["volume_model"], paths["volume_manifest"], device="cpu")
                        if runtime.manifest.target == target.key:
                            mod_volume = True
                    except Exception:
                        pass
            
            mod_clinical = False
            for kind, validation_model in (
                ("volume", paths["volume_model"]),
                ("classifier", paths["classifier"]),
                ("detector", paths["detector"]),
            ):
                if not validation_model.is_file():
                    continue
                catalog_entry = catalogued_model_entry(
                    validation_model, target.key, kind, modality, base=target_root
                )
                if catalog_entry is None:
                    continue
                if not probe_runtime_capability(
                    validation_model, kind, expected_labels=catalog_entry["labels"]
                )[0]:
                    continue
                clinical, _ = clinical_validation_status(paths["clinical_validation"], validation_model)
                if clinical:
                    mod_clinical = True
                    break
            
            modality_canonical = _canonical_modality(modality)
            if modality_canonical:
                modality_caps[modality_canonical] = {
                    "runtime_ready": mod_classification or mod_localization or mod_volume,
                    "classification_ready": mod_classification,
                    "localization_ready": mod_localization,
                    "volume_ready": mod_volume,
                    "clinical_validation_ready": mod_clinical,
                }
        
        modality_capabilities[target.key] = modality_caps
        target_capabilities[target.key] = {
            "runtime_ready": classification or localization or volume,
            "classification_ready": classification,
            "localization_ready": localization,
            "volume_ready": volume,
            "clinical_validation_ready": clinical,
        }
        verified_target_model_paths[target.key] = verified_model_paths

    ready_targets = [target for target in COMMON_CANCER_TARGETS if target_capabilities[target.key]["runtime_ready"]]
    classification_ready = any(item["classification_ready"] for item in target_capabilities.values())
    localization_ready = any(item["localization_ready"] for item in target_capabilities.values())
    volume_ready = any(item["volume_ready"] for item in target_capabilities.values())
    clinical_ready = any(item["clinical_validation_ready"] for item in target_capabilities.values())
    model_ready = bool(ready_targets)
    resolved_model_path = next(
        (
            path
            for target in ready_targets
            for path in verified_target_model_paths[target.key]
        ),
        None,
    )
    using_fallback_model = bool(
        model_ready
        and resolved_model_path is not None
        and config.allow_fallback_model
        and config.fallback_model_path is not None
        and resolved_model_path.resolve(strict=False) == Path(config.fallback_model_path).resolve(strict=False)
    )
    model_message = (
        f"{len(ready_targets)}/{len(COMMON_CANCER_TARGETS)} nhóm có checkpoint vượt runtime probe; "
        f"định vị {'có' if localization_ready else 'thiếu'}; volume 3D {'có' if volume_ready else 'thiếu'}; "
        f"kiểm định độc lập {'có' if clinical_ready else 'thiếu'}"
    )
    if not model_ready:
        model_message = "Không có checkpoint y khoa vượt runtime probe trong các model path đã cấu hình; " + model_message
    elif resolved_model_path is not None:
        model_message = f"Model runtime đã probe thành công: {resolved_model_path}; " + model_message
    unique_messages = list(dict.fromkeys(target_messages))
    if unique_messages:
        affected_targets = list(dict.fromkeys(message.split(":", 1)[0] for message in unique_messages))
        target_summary = ", ".join(affected_targets[:4])
        if len(affected_targets) > 4:
            target_summary += f" và {len(affected_targets) - 4} nhóm khác"
        model_message += (
            f"; bỏ qua {len(unique_messages)} file local chưa có catalog/hash (không deserialize); "
            f"nhóm có file: {target_summary}"
        )

    return MedicalSystemStatus(
        configured_model_path=config.model_path,
        resolved_model_path=resolved_model_path,
        allow_fallback_model=config.allow_fallback_model,
        using_fallback_model=using_fallback_model,
        model_ready=model_ready,
        model_message=model_message,
        report_files=count_files(report_dir),
        normalized_files=count_files(normalized_dir),
        overlay_files=count_files(overlay_dir),
        export_files=count_files(export_dir),
        case_db_path=case_db_path,
        case_count=_count_cases(case_db_path),
        screening_targets=tuple(
            (target.label, target_capabilities[target.key]["runtime_ready"]) for target in COMMON_CANCER_TARGETS
        ),
        analyzed_cancers=tuple(target.label for target in ready_targets),
        analyzed_modalities=_ready_modalities(modality_capabilities),
        classification_ready=classification_ready,
        localization_ready=localization_ready,
        volume_ready=volume_ready,
        clinical_validation_ready=clinical_ready,
        all_targets_ready=len(ready_targets) == len(COMMON_CANCER_TARGETS),
        target_capabilities=target_capabilities,
        modality_capabilities=modality_capabilities,
    )


def recommended_medical_commands(status: MedicalSystemStatus) -> list[str]:
    commands: list[str] = []
    if not status.model_ready:
        commands.append(
            "Chỉ dùng checkpoint do người vận hành cung cấp sau khi catalog có license, SHA256, target/modality, labels "
            "và đánh giá patient-split; sau admission, chạy run_doctor.py để kiểm tra runtime."
        )
    if any((status.report_files, status.normalized_files, status.overlay_files, status.export_files)):
        commands.append("python entrypoints/run_chat.py --cleanup-output --older-than-days 30")
    if hasattr(status, "localization_ready") and not status.localization_ready:
        commands.append("Chỉ thêm detector đã admission vào catalog theo đúng target và modality; không chép file trực tiếp")
    if hasattr(status, "volume_ready") and not status.volume_ready:
        commands.append("Volume 3D chưa được catalog/downloader hỗ trợ; giữ capability này ở trạng thái chưa sẵn sàng")
    if hasattr(status, "clinical_validation_ready") and not status.clinical_validation_ready:
        commands.append(
            "Cần đánh giá cohort độc lập và chữ ký Ed25519 của đơn vị phê duyệt; cấu hình public key tin cậy trước khi bật clinical readiness"
        )
    return commands
