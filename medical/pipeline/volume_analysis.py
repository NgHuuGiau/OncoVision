from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from medical.compliance import MEDICAL_DISCLAIMER
from medical.dashboard import write_inference_dashboard
from medical.pipeline.dataclasses import (
    DetectionFinding,
    MedicalAnalysisResult,
    MedicalImageAnalyzerConfig,
)
from medical.reporting import write_case_report
from medical.validator import ValidationResult
from medical.volume_inference import (
    TorchVolumeRuntime,
    load_medical_volume,
    render_volume_overlay,
)

ProgressCallback = Callable[[str, float], None] | None

# TotalSegmentator/atlas labels describe organs, not oncological lesions.
_ANATOMY_LABELS = frozenset({
    "spleen", "kidney_right", "kidney_left", "gallbladder", "liver", "stomach", "pancreas",
    "adrenal_gland_right", "adrenal_gland_left", "lung_upper_lobe_left", "lung_lower_lobe_left",
    "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right", "esophagus",
    "trachea", "thyroid_gland", "small_bowel", "duodenum", "colon", "urinary_bladder",
    "prostate", "kidney_cyst_left", "kidney_cyst_right",
})


def _is_anatomical_only(detections: list[DetectionFinding]) -> bool:
    return bool(detections) and all(item.label.strip().lower() in _ANATOMY_LABELS for item in detections)


class VolumeAnalysisHost(Protocol):
    config: MedicalImageAnalyzerConfig
    _volume_runtime: TorchVolumeRuntime | None
    _volume_runtime_path: tuple[Path, Path] | None

    def _target_key_from_body_region(self, body_region: str | None) -> str | None: ...

    def _target_paths(self, target_key: str, modality: str | None = None) -> dict[str, Any]: ...

    def _is_catalogued_model(
        self,
        path: Path,
        kind: str,
        target_key: str | None = None,
        modality: str | None = None,
    ) -> bool: ...

    def _deidentify_input(self, source: Path) -> Path | None: ...

    def _write_volume_mask(self, mask: np.ndarray | None, volume: Any, *, patient_code: str) -> Path | None: ...

    def _classify_findings(self, detections: list[DetectionFinding]) -> tuple[str, bool, str, float]: ...

    @staticmethod
    def _call_progress(cb: ProgressCallback, stage: str, pct: float) -> None: ...


def analyze_volume(
    analyzer: VolumeAnalysisHost,
    source: Path,
    *,
    validation: ValidationResult,
    patient_code: str,
    case_id: int | None,
    requested_target_key: str | None,
    progress_callback: ProgressCallback,
    started_at: float,
) -> MedicalAnalysisResult:
    host = analyzer
    target_key = requested_target_key or host._target_key_from_body_region(validation.body_region)
    if target_key is None:
        raise ValueError("UNKNOWN_3D_TARGET: Không xác định được nhóm ung thư cho volume 3D.")
    paths = host._target_paths(target_key, validation.modality)
    model_path = paths["volume_model"]
    manifest_path = paths["volume_manifest"]
    if model_path is None or manifest_path is None or not model_path.is_file() or not manifest_path.is_file():
        raise ValueError(
            f"MISSING_3D_MODEL: Cần cả volume.pt2 (hoặc volume.pt cũ) và volume.json trong "
            f"{paths['directory']} để phân tích {target_key} trên MRI/CT 3D."
        )
    if not host._is_catalogued_model(model_path, "volume", target_key, validation.modality):
        raise ValueError("UNADMITTED_3D_MODEL: Volume 3D chưa được catalog/downloader hỗ trợ; không nạp file local.")
    runtime_paths = (model_path, manifest_path)
    if host._volume_runtime is None or (
        host._volume_runtime_path is not None and host._volume_runtime_path != runtime_paths
    ):
        host._volume_runtime = TorchVolumeRuntime(model_path, manifest_path)
        host._volume_runtime_path = runtime_paths
    if host._volume_runtime.manifest.target != target_key:
        raise ValueError("TARGET_MODEL_MISMATCH: target trong volume.json không khớp nhóm ung thư đã chọn.")

    deidentified_source = host._deidentify_input(source) if source.is_dir() else None
    analysis_source = deidentified_source or source
    host._call_progress(progress_callback, "Loading 3D volume...", 0.20)
    volume = load_medical_volume(
        analysis_source,
        max_voxels=host.config.max_volume_voxels,
        input_modalities=host._volume_runtime.manifest.input_modalities,
    )
    host._call_progress(progress_callback, "Running 3D inference...", 0.50)
    inference = host._volume_runtime.predict(volume)
    volume_mask_path = host._write_volume_mask(inference.mask, volume, patient_code=patient_code)
    normalized_path, processed_path = render_volume_overlay(
        volume,
        inference,
        host.config.processed_dir,
        host.config.overlay_dir,
        patient_code=patient_code,
    )
    detections = [
        DetectionFinding(label=str(item["label"]), confidence=float(item["confidence"]), bbox=None)
        for item in inference.predictions
    ]
    if not detections and inference.findings:
        detections = [
            DetectionFinding(label=item.label, confidence=item.confidence, bbox=None)
            for item in inference.findings
        ]
    volume_findings = [
        {
            "label": item.label,
            "confidence": item.confidence,
            "bbox_voxel": list(item.bbox_voxel),
            "bbox_mm": [round(value, 3) for value in item.bbox_mm],
            "coordinate_system": volume.coordinate_system,
            "voxel_count": item.voxel_count,
            "volume_mm3": round(item.volume_mm3, 3),
        }
        for item in inference.findings
    ]
    anatomical_only = _is_anatomical_only(detections)
    if anatomical_only:
        risk_level = "uncertain"
        suspected_malignant = False
        average_confidence = sum(item.confidence for item in detections) / len(detections)
        recommendation = (
            "Model 3D chỉ phân đoạn cấu trúc giải phẫu, không phải mô hình phát hiện ung thư. "
            "Không dùng các nhãn này để kết luận có hay không tổn thương ác tính; cần bác sĩ đánh giá."
        )
    else:
        risk_level, suspected_malignant, recommendation, average_confidence = host._classify_findings(detections)
    warnings = sorted(set(validation.quality_warnings))
    if anatomical_only:
        warnings.append("Model 3D chỉ trả về nhãn giải phẫu, không có nhãn tổn thương ung thư.")
    if not volume_findings:
        warnings.append("Model 3D không trả về vùng tổn thương vượt ngưỡng segmentation.")
    elapsed = time.monotonic() - started_at
    payload = {
        "case_id": case_id,
        "patient_code": patient_code,
        "source_image": str(source),
        "normalized_image": str(normalized_path),
        "processed_image": str(processed_path),
        "model_name": model_path.name,
        "input_dimension": "3d",
        "volume_shape": list(volume.array.shape),
        "spacing_xyz_mm": list(volume.spacing_xyz),
        "coordinate_system": volume.coordinate_system,
        "risk_level": risk_level,
        "suspected_malignant": suspected_malignant,
        "clinical_assessment_available": False,
        "average_confidence": average_confidence,
        "recommendation": recommendation,
        "detections": [{"label": item.label, "confidence": item.confidence, "bbox": None} for item in detections],
        "volume_findings": volume_findings,
        "volume_mask_path": str(volume_mask_path) if volume_mask_path else None,
        "localization_available": bool(volume_findings),
        "quality_warnings": warnings,
        "stages": {
            "validate": {
                "status": validation.status,
                "confidence": max(validation.modality_confidence, validation.body_region_confidence),
                "message": validation.message,
            },
            "volume_inference": {
                "status": "success",
                "confidence": average_confidence,
                "message": "Đã chạy model 3D trên toàn volume.",
            },
        },
        "disclaimer": MEDICAL_DISCLAIMER,
        "gradcam_overlays": [],
        "deidentified": deidentified_source is not None,
        "dicom_info": None,
        "modality": validation.modality or volume.modality,
        "body_region": validation.body_region or target_key,
        "analysis_time_seconds": elapsed,
    }
    host._call_progress(progress_callback, "Writing 3D report...", 0.90)
    report_json_path, report_md_path, _ = write_case_report(host.config.reports_dir, payload)
    write_inference_dashboard(
        host.config.reports_dir,
        {
            "patient_code": patient_code,
            "source_image": str(source),
            "risk_level": risk_level,
            "suspected_malignant": suspected_malignant,
            "clinical_assessment_available": False,
            "average_confidence": average_confidence,
            "detection_count": len(volume_findings),
            "quality_warnings": warnings,
            "model_name": model_path.name,
        },
    )
    return MedicalAnalysisResult(
        case_id=case_id,
        patient_code=patient_code,
        source_image=source,
        normalized_image=normalized_path,
        processed_image=processed_path,
        report_json_path=report_json_path,
        report_md_path=report_md_path,
        detections=detections,
        risk_level=risk_level,
        suspected_malignant=suspected_malignant,
        recommendation=recommendation,
        disclaimer=MEDICAL_DISCLAIMER,
        average_confidence=average_confidence,
        model_name=model_path.name,
        quality_warnings=warnings,
        stage_confidences={
            "validate": max(validation.modality_confidence, validation.body_region_confidence),
            "volume_inference": average_confidence,
        },
        stage_messages={
            "validate": validation.message or "",
            "volume_inference": "Đã chạy model 3D trên toàn volume.",
        },
        deidentified_source=deidentified_source,
        analysis_time_seconds=elapsed,
        modality=validation.modality or volume.modality,
        body_region=validation.body_region or target_key,
        input_dimension="3d",
        volume_findings=volume_findings,
        volume_shape=tuple(int(value) for value in volume.array.shape),
        volume_spacing_xyz_mm=volume.spacing_xyz,
        volume_coordinate_system=volume.coordinate_system,
        volume_mask_path=volume_mask_path,
    )