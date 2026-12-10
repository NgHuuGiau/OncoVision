from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from medical.cancer_catalog import supported_cancer_labels, supported_cancer_modalities
from medical.case_payloads import build_detection_metadata
from medical.compliance import MEDICAL_DISCLAIMER
from medical.exceptions import TargetNotAllowedError
from medical.pipeline import MedicalImageAnalyzer
from medical.reporting import update_case_report_case_id
from medical.storage import MedicalCaseDatabase

ProgressCallback = Callable[[str, float], None] | None


@dataclass(frozen=True)
class MedicalChatResponse:
    reply_text: str
    attachment_path: str | None
    attachment_kind: Literal["image", "text", "camera"] | None
    metadata_json: str


class MedicalChatService:
    def __init__(
        self,
        analyzer: MedicalImageAnalyzer | None = None,
        case_db: MedicalCaseDatabase | None = None,
    ) -> None:
        self.analyzer = analyzer or MedicalImageAnalyzer()
        self.case_db = case_db or MedicalCaseDatabase()

    def check_ready(self) -> Path:
        return self.analyzer.ensure_ready()

    def analyze_attachment(
        self,
        *,
        image_path: str | Path,
        patient_code: str,
        user_prompt: str = "",
        target_key: str | None = None,
        modality: str | None = None,
        target_source: str | None = None,
        modality_source: str | None = None,
        patient_age: str | None = None,
        patient_sex: str | None = None,
        clinical_note: str | None = None,
        progress_callback: ProgressCallback = None,
    ) -> MedicalChatResponse:
        try:
            result = self.analyzer.analyze_image(
                image_path,
                patient_code=patient_code,
                target_key=target_key,
                requested_modality=modality,
                progress_callback=progress_callback,
            )
        except TargetNotAllowedError as exc:
            reply_text = (
                f"❌ **Không được phép** — Mã BN: {patient_code}\n\n"
                f"Chi tiết: {exc}\n\n"
                f"*{MEDICAL_DISCLAIMER}*"
            )
            return MedicalChatResponse(
                reply_text=reply_text,
                attachment_path=None,
                attachment_kind=None,
                metadata_json="{}",
            )
        except ValueError as exc:
            message = str(exc)
            if ": " in message:
                error_code, error_message = message.split(": ", 1)
            else:
                error_code = "UNKNOWN_ERROR"
                error_message = message
            reply_text = (
                f"❌ **Lỗi phân tích** — Mã BN: {patient_code}\n\n"
                f"Mã lỗi: {error_code}\n"
                f"Chi tiết: {error_message}\n\n"
                f"Vui lòng tải lên ảnh y khoa hợp lệ (CT, MRI, PET/CT, X-quang, siêu âm, mammogram...).\n\n"
                f"*{MEDICAL_DISCLAIMER}*"
            )
            return MedicalChatResponse(
                reply_text=reply_text,
                attachment_path=None,
                attachment_kind=None,
                metadata_json="{}",
            )
        case_metadata = build_detection_metadata(
            result,
            user_prompt=user_prompt,
            requested_target=target_key,
            requested_modality=modality,
            target_source=target_source,
            modality_source=modality_source,
        )
        case_id = self.case_db.save_case(
            patient_code=result.patient_code,
            image_path=str(result.source_image),
            processed_image_path=str(result.processed_image),
            report_json_path=str(result.report_json_path),
            report_md_path=str(result.report_md_path),
            suspected_malignant=result.suspected_malignant,
            risk_level=result.risk_level,
            recommendation=result.recommendation,
            metadata=case_metadata,
        )
        update_case_report_case_id(
            result.report_json_path,
            result.report_md_path,
            case_id=case_id,
        )
        gradcam_paths = list(result.gradcam_overlays) if result.gradcam_overlays else []
        dicom_info = result.dicom_info or {}
        metadata = {
            "medical_case_id": case_id,
            "risk_level": result.risk_level,
            "suspected_malignant": result.suspected_malignant,
            "suspected_cancer": target_key,
            "clinical_assessment_available": False,
            "patient_code": patient_code if patient_code and patient_code not in ("WEB_UPLOAD", "MULTI_UPLOAD", "DRAG_DROP", "CAMERA_CAPTURE") else None,
            "patient_age": patient_age,
            "patient_sex": patient_sex,
            "clinical_note": clinical_note,
            "image_path": str(result.source_image),
            "localization_available": bool(result.volume_findings)
            or any(item.bbox or item.segmentation for item in result.detections),
            "processed_image_path": str(result.processed_image),
            "gradcam_overlays": gradcam_paths,
            "dicom_info": dicom_info,
            "report_json_path": str(result.report_json_path),
            "report_md_path": str(result.report_md_path),
            "report_html_path": str(result.report_json_path.with_suffix(".html")),
            "recommendation": result.recommendation,
            "model_name": result.model_name,
            "average_confidence": result.average_confidence,
            "quality_warnings": result.quality_warnings,
            "supported_screening_targets": supported_cancer_labels(),
            "supported_modalities": supported_cancer_modalities(),
            "detections": [
                {
                    "label": item.label,
                    "confidence": item.confidence,
                    "bbox": list(item.bbox) if item.bbox else None,
                    "bbox_reliable": getattr(item, "bbox_reliable", True),
                    "bbox_image_size": list(item.bbox_image_size) if item.bbox_image_size else None,
                    "bbox_source": list(item.bbox_source) if item.bbox_source else None,
                    "bbox_source_image_size": list(item.bbox_source_image_size) if item.bbox_source_image_size else None,
                    "segmentation": [list(point) for point in item.segmentation] if item.segmentation else None,
                    "frame_index": item.frame_index,
                    "timestamp_seconds": item.timestamp_seconds,
                }
                for item in result.detections
            ],
            "predicted_labels": [item.label for item in result.detections],
            "modality": result.modality,
            "body_region": result.body_region,
            "input_dimension": result.input_dimension,
            "volume_findings": result.volume_findings,
            "volume_shape": result.volume_shape,
            "volume_spacing_xyz_mm": result.volume_spacing_xyz_mm,
            "volume_coordinate_system": result.volume_coordinate_system,
            "segmentation_mask_path": (
                str(result.segmentation_mask_path) if result.segmentation_mask_path else None
            ),
            "analyzed_frame_count": result.analyzed_frame_count,
            "representative_frame_index": result.representative_frame_index,
            "volume_mask_path": str(result.volume_mask_path) if result.volume_mask_path else None,
            "requested_target": target_key,
            "requested_modality": modality,
            "target_source": target_source,
            "modality_source": modality_source,
            "user_selected_target_warning": (
                "Nhóm ung thư do người dùng chọn. Hệ thống không kiểm tra ảnh có thuộc cơ quan này hay không."
                if target_key and target_source not in (None, "dicom", "classifier_guess")
                else None
            ),
        }
        top_detections = result.detections[:3]
        if result.detections:
            detection_summary = "\n".join(
                f"• {item.label}: điểm dự đoán {item.confidence*100:.1f}%" for item in top_detections
            )
        else:
            detection_summary = "model không trả về nhãn dự đoán"
        quality_text = (
            f"\n⚠️ Cảnh báo: {'; '.join(result.quality_warnings)}"
            if result.quality_warnings
            else ""
        )
        risk_text = "⚪ Đánh giá lâm sàng: chưa thực hiện"
        grad_summary = ""
        if result.gradcam_overlays:
            grad_summary = f"\n📊 Grad-CAM: {len(result.gradcam_overlays)} heatmap; chỉ minh họa ảnh hưởng đến dự đoán, không xác nhận ranh giới tổn thương."
        elapsed = result.analysis_time_seconds
        time_str = f"{elapsed:.1f}s" if elapsed > 0 else ""
        # Xây dựng thông tin lâm sàng nếu có
        clinical_info_parts = []
        if patient_age:
            clinical_info_parts.append(f"Tuổi: {patient_age}")
        if patient_sex:
            clinical_info_parts.append(f"Giới tính: {patient_sex}")
        if clinical_note:
            clinical_info_parts.append(f"Lâm sàng: {clinical_note}")
        clinical_info_line = " | ".join(clinical_info_parts)
        clinical_info_text = f"\n📝 {clinical_info_line}" if clinical_info_line else ""

        reply_text = (
            f"📋 **Kết quả phân tích** — Mã BN: {patient_code}\n\n"
            f"{risk_text}\n"
            f"🎯 Vùng chọn: {result.body_region or 'chưa xác định'} | Modality: {result.modality or 'chưa xác định'}\n"
            f"{clinical_info_text}\n"
            f"🔬 Nhãn dự đoán: {len(result.detections)}\n"
            f"{detection_summary}\n"
            f"{grad_summary}"
            f"{quality_text}\n\n"
            f"💡 {result.recommendation}\n"
            + (f"⏱ {time_str}\n" if time_str else "")
            + f"\n*{result.disclaimer}*"
        )
        return MedicalChatResponse(
            reply_text=reply_text,
            attachment_path=str(result.processed_image),
            attachment_kind="image",
            metadata_json=json.dumps(metadata, ensure_ascii=False),
        )
