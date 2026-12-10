from __future__ import annotations

"""Upload & analyze routes: api/upload, api/analyze."""

import json
import time
import uuid
from pathlib import Path

from fastapi import Form, HTTPException, Request
from starlette.datastructures import UploadFile

from app.chat_ui.models import ChatMessage
from entrypoints.web.exceptions import (
    ConfigurationError,
    InferenceError,
    ModelNotReadyError,
    ValidationError,
)
from entrypoints.web.shared import (
    ANALYSIS_SEMAPHORE,
    MAX_FORM_BYTES,
    MAX_UPLOAD_BYTES,
    OUTPUT_DIR,
    STAFF_REQUIRED,
    WEB_UPLOADS_DIR,
    _can_read_case,
    _has_allowed_magic,
    _require_ready_capability,
    _safe_path,
    _save_upload,
    _validate_target_input,
    get_case_db,
    get_db,
    get_medical_service,
    logger,
)
from medical.cancer_model_registry import target_model_paths
from medical.chat_service import MedicalChatResponse
from medical.compliance import get_audit_trail
from medical.exceptions import TargetNotAllowedError
from medical.pipeline import build_default_medical_analyzer_config
from medical.pipeline.gate import check_allowed


def register_upload_analyze_routes(app):
    """Register upload and analyze routes."""

    @app.post("/api/upload", dependencies=[STAFF_REQUIRED])
    async def upload_file(request: Request):
        raw_length = request.headers.get("content-length")
        if raw_length is None:
            raise HTTPException(status_code=411, detail="Cần Content-Length để giới hạn dung lượng tải lên.")
        if int(raw_length) > MAX_UPLOAD_BYTES + MAX_FORM_BYTES:
            raise HTTPException(status_code=413, detail="File vượt quá dung lượng cho phép.")

        form = await request.form(max_files=1, max_fields=1)
        try:
            file = form.get("file")
            if not isinstance(file, UploadFile) or not file.filename:
                raise HTTPException(status_code=400, detail="Không có file được chọn.")
            filename = Path(file.filename.replace("\\", "/")).name
            if not filename or filename in {".", ".."}:
                raise HTTPException(status_code=400, detail="Tên file không hợp lệ.")
            lower_name = filename.lower()
            allowed_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".dcm", ".mp4", ".avi", ".mov", ".mkv"}
            if Path(filename).suffix.lower() not in allowed_ext and not lower_name.endswith((".nii", ".nii.gz")):
                raise HTTPException(status_code=400, detail=f"Định dạng file không được hỗ trợ: {filename}")
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            token = uuid.uuid4().hex[:10]
            safe_name = f"{timestamp}_{token}_{filename}"
            WEB_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            stored_path = WEB_UPLOADS_DIR / safe_name
            size_bytes = await _save_upload(file, stored_path)
            if not _has_allowed_magic(stored_path, filename):
                stored_path.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail="Nội dung file không khớp định dạng cho phép.")
            upload_id = get_db().add_web_upload(
                filename=filename,
                stored_path=str(stored_path),
                size_bytes=size_bytes,
                mime_type=file.content_type or "application/octet-stream",
            )

            from medical.dataset import (
                AVAILABLE_MODALITIES_BY_TARGET_KEY,
                infer_medical_upload_context_with_source,
            )
            from medical.validator import _canonical_modality
            target_key, modality, target_source, modality_source = infer_medical_upload_context_with_source(str(stored_path))
            logger.info("Auto-detect result: target_key=%s, modality=%s, target_source=%s, modality_source=%s, available_mods=%s", target_key, modality, target_source, modality_source, AVAILABLE_MODALITIES_BY_TARGET_KEY.get(target_key or "", ()))
            
            available_mods = AVAILABLE_MODALITIES_BY_TARGET_KEY.get(target_key or "", ())
            
            # Canonicalize modality before checking
            modality = _canonical_modality(modality) or modality
            
            # Check if detected modality is from trusted source (DICOM tag, filename hint, classifier)
            modality_from_trusted = modality_source in ("filename_hint", "dicom", "classifier_guess")
            
            # If modality is from trusted source but not in available mods for this target -> REJECT
            if modality_from_trusted and modality and modality not in available_mods:
                raise HTTPException(
                    status_code=400,
                    detail=f"Ảnh là {modality} {target_key or ''}, hệ thống hiện chỉ hỗ trợ {', '.join(available_mods)} cho nhóm này. Vui lòng chọn đúng nhóm/loại ảnh."
                )
            
            # Fallback ONLY when modality is unknown (not from trusted source) and target has default
            if not modality and available_mods:
                modality = available_mods[0]
                modality_source = "fallback"
                logger.info("Modality fallback for %s: using %s (unknown modality)", target_key, modality)
            
            # If still no modality but target detected -> will be handled at analyze time
            
            # Check if this looks like a non-medical image (no target detected and generic modality)
            if target_key is None and modality in ("CT", "MRI", "Siêu âm", "X-quang ngực", "PET/CT", "PET"):
                modality = ""
                modality_source = None
                logger.warning("Possible non-medical image: target=None, generic modality=%s", modality)
            
            logger.info("Da upload medical file (%d bytes), context: %s / %s", size_bytes, target_key, modality)
            return {
                "ok": True,
                "upload_id": upload_id,
                "filename": filename,
                "stored_path": str(stored_path),
                "size_bytes": size_bytes,
                "detected_target": target_key,
                "detected_modality": modality,
                "detected_target_source": target_source,
                "detected_modality_source": modality_source,
            }
        finally:
            await form.close()

    @app.post("/api/analyze", dependencies=[STAFF_REQUIRED])
    def analyze_image(
        request: Request,
        image_path: str = Form(""),
        patient_code: str = Form("WEB"),
        user_prompt: str = Form(""),
        conversation_id: int = Form(0),
        target_key: str = Form(""),  # required - empty string if not provided
        modality: str = Form(""),
        target_source: str = Form(""),
        modality_source: str = Form(""),
        patient_age: str = Form(""),
        patient_sex: str = Form(""),
        clinical_note: str = Form(""),
    ):
        actor = request.state.current_user
        # CỔNG DUY NHẤT: Check allow-list TRƯỚC khi tạo analyzer
        if not target_key or not target_key.strip():
            raise HTTPException(status_code=400, detail="Chưa chọn nhóm ung thư.")
        allowed = build_default_medical_analyzer_config().allowed_models
        try:
            check_allowed(allowed, target_key, modality)
        except TargetNotAllowedError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        
        target = _validate_target_input(target_key, modality)
        if not image_path or not image_path.strip():
            raise HTTPException(status_code=400, detail="Thieu file anh.")
        stored = _safe_path(OUTPUT_DIR, image_path)
        if stored is None:
            raise HTTPException(status_code=400, detail=f"Không tìm thấy file hợp lệ: {image_path}")
        _require_ready_capability(target)
        # ACL: nếu ảnh đã thuộc một ca bệnh, chỉ cho phép người có quyền xem ca đó phân tích (R-M1).
        case_record = get_case_db().get_case_by_image_path(str(stored))
        if case_record is not None and not _can_read_case(case_record, actor):
            raise HTTPException(status_code=403, detail="Bạn không được phân tích ảnh của ca bệnh này.")
        pc = patient_code or f"WEB-{uuid.uuid4().hex[:8].upper()}"
        if not ANALYSIS_SEMAPHORE.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="Hệ thống đang phân tích một ca khác. Vui lòng thử lại sau.")
        try:
            service = get_medical_service()
            response: MedicalChatResponse = service.analyze_attachment(
                image_path=str(stored),
                patient_code=pc,
                user_prompt=user_prompt,
                target_key=target.key,
                modality=modality or None,
                target_source=target_source or None,
                modality_source=modality_source or None,
                patient_age=patient_age or None,
                patient_sex=patient_sex or None,
                clinical_note=clinical_note or None,
            )
        except ValueError as exc:
            detail = str(exc)
            if detail.startswith("Cau hinh medical khong hop le"):
                logger.error("Medical config invalid: %s", detail)
                raise ConfigurationError("Cấu hình hệ thống chưa đúng. Vui lòng kiểm tra nhật ký hệ thống.")
            if "MISSING_3D_MODEL" in detail or "chua co model" in detail.lower():
                raise ModelNotReadyError(detail)
            _, _, message = detail.partition(":")
            raise ValidationError(message.strip() or detail)
        except FileNotFoundError as exc:
            raise ModelNotReadyError(str(exc))
        except TargetNotAllowedError as exc:
            raise ValidationError(str(exc))
        except RuntimeError as exc:
            # Handle blocked models from fail-closed loader
            error_msg = str(exc)
            if "Model load blocked" in error_msg or "Key mismatch after remap" in error_msg or ("Target" in error_msg and "not in allow-list" in error_msg):
                logger.warning("Model blocked: %s", error_msg)
                raise ModelNotReadyError(f"Model không sẵn sàng: {error_msg}")
            logger.error("Phân tích ảnh thất bại (RuntimeError): %s", error_msg)
            raise InferenceError("Không thể phân tích ảnh. Vui lòng thử lại hoặc kiểm tra nhật ký hệ thống.", cause=exc)
        except Exception as exc:
            logger.error("Phân tích ảnh thất bại: %s", exc)
            raise InferenceError("Không thể phân tích ảnh. Vui lòng thử lại hoặc kiểm tra nhật ký hệ thống.", cause=exc)
        finally:
            ANALYSIS_SEMAPHORE.release()
        metadata = json.loads(response.metadata_json) if response.metadata_json else {}
        case_id = metadata.get("medical_case_id")
        # Ghi audit trail cho inference (R-H7)
        try:
            audit = get_audit_trail()
            model_paths = target_model_paths(target.key, modality=modality or None)
            audit.log_inference(
                user=actor.username,
                target_key=target.key,
                model_path=str(model_paths.get("classifier", "")),
                classification=metadata.get("suspected_cancer"),
                confidence=metadata.get("confidence"),
                detections_count=(
                    len(metadata.get("detections", []))
                    if isinstance(metadata.get("detections"), list)
                    else None
                ),
                image_path=str(stored),
            )
        except Exception as exc:
            logger.error("Không ghi được audit trail inference: %s", exc)
        if actor.role == "clinician" and isinstance(case_id, int):
            if not get_case_db().assign_case(case_id, actor.username):
                logger.error("Không thể gán ca #%s cho nhân viên %s.", case_id, actor.username)

        if conversation_id and get_db().conversation_exists(conversation_id):
            return {
                "ok": True,
                "conversation_id": conversation_id,
                "reply_text": response.reply_text,
                "attachment_path": response.attachment_path,
                "attachment_kind": response.attachment_kind,
                "metadata": metadata,
                "metadata_json": response.metadata_json,
            }
        fname = Path(image_path).name
        title = f"Phân tích {fname}"
        db = get_db()
        conv_id = db.create_conversation(title=title, subtitle=pc, owner=actor.username)
        user_msg = ChatMessage(sender="user", text=user_prompt or f"Phân tích ảnh: {fname}")
        db.add_message(conv_id, user_msg)
        assistant_msg = ChatMessage(
            sender="assistant",
            text=response.reply_text,
            attachment_path=response.attachment_path,
            attachment_kind=response.attachment_kind,
            metadata_json=response.metadata_json,
        )
        db.add_message(conv_id, assistant_msg)
        return {
            "ok": True,
            "conversation_id": conv_id,
            "reply_text": response.reply_text,
            "attachment_path": response.attachment_path,
            "attachment_kind": response.attachment_kind,
            "metadata": metadata,
            "metadata_json": response.metadata_json,
        }
