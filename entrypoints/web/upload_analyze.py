from __future__ import annotations

"""Upload & analyze routes: api/upload, api/analyze."""

import json
import shutil
import tempfile
import time
import uuid
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

from fastapi import Form, HTTPException, Request
from PIL import Image, UnidentifiedImageError
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.responses import FileResponse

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
from medical.kidney_ct_research import (
    load_kidney_ct_research_model,
    predict_kidney_ct_slice,
)
from medical.lung_ct_3d_research import (
    MAX_PATCH_BYTES as MAX_LUNG_CT_3D_PATCH_BYTES,
)
from medical.lung_ct_3d_research import (
    MAX_PATCH_VOXELS as MAX_LUNG_CT_3D_PATCH_VOXELS,
)
from medical.lung_ct_3d_research import (
    load_lung_ct_3d_research_model,
    predict_lung_ct_nodule_patch,
    validate_lung_ct_nodule_patch,
)
from medical.lung_ct_research import load_lung_ct_research_model, predict_lung_ct_slice
from medical.pipeline import build_default_medical_analyzer_config
from medical.pipeline.gate import check_allowed
from medical.prostate_provicnet_research import (
    MAX_VOLUME_VOXELS as PROVICNET_MAX_VOLUME_VOXELS,
)
from medical.prostate_provicnet_research import (
    predict_provicnet,
    validate_provicnet_mri_inputs,
    validate_provicnet_trus_inputs,
)
from medical.renal_net_research import (
    predict_renal_net_mri,
    validate_renal_net_mri_volume,
)

MAX_RESEARCH_IMAGE_BYTES = 20 * 1024 * 1024
MAX_RESEARCH_IMAGE_PIXELS = 40_000_000
MAX_RESEARCH_VOLUME_BYTES = 512 * 1024 * 1024
MAX_RESEARCH_VOLUME_VOXELS = 64_000_000
MAX_PROVICNET_UPLOAD_BYTES = 512 * 1024 * 1024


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

    @app.post("/api/research/kidney-ct", dependencies=[STAFF_REQUIRED])
    async def research_kidney_ct(request: Request):
        """Run the quarantined kidney CT checkpoint outside clinical inference."""
        raw_length = request.headers.get("content-length")
        if raw_length is None:
            raise HTTPException(status_code=411, detail="Cần Content-Length để giới hạn dung lượng tải lên.")
        try:
            content_length = int(raw_length)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Content-Length không hợp lệ.") from exc
        if content_length > MAX_RESEARCH_IMAGE_BYTES + MAX_FORM_BYTES:
            raise HTTPException(status_code=413, detail="Ảnh nghiên cứu vượt quá 20 MB.")

        form = await request.form(max_files=1, max_fields=1)
        try:
            uploaded = form.get("file")
            if not isinstance(uploaded, UploadFile) or not uploaded.filename:
                raise HTTPException(status_code=400, detail="Cần gửi một ảnh CT lát cắt 2D trong trường `file`.")
            payload = await uploaded.read(MAX_RESEARCH_IMAGE_BYTES + 1)
            if len(payload) > MAX_RESEARCH_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="Ảnh nghiên cứu vượt quá 20 MB.")
            try:
                with Image.open(BytesIO(payload)) as decoded:
                    if decoded.format not in {"JPEG", "PNG", "BMP", "WEBP", "TIFF"}:
                        raise HTTPException(status_code=400, detail="Chỉ nhận ảnh JPEG, PNG, BMP, WebP hoặc TIFF.")
                    if getattr(decoded, "n_frames", 1) != 1:
                        raise HTTPException(status_code=400, detail="Chỉ nhận ảnh đơn khung 2D, không nhận ảnh động hoặc TIFF nhiều trang.")
                    if decoded.width * decoded.height > MAX_RESEARCH_IMAGE_PIXELS:
                        raise HTTPException(status_code=413, detail="Ảnh vượt giới hạn 40 megapixel.")
                    decoded.load()
                    image = decoded.copy()
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
                raise HTTPException(status_code=400, detail="Tệp không phải ảnh 2D hợp lệ; DICOM và volume không được hỗ trợ ở endpoint này.") from exc
        finally:
            await form.close()

        if not ANALYSIS_SEMAPHORE.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="Hệ thống đang xử lý một yêu cầu khác. Vui lòng thử lại sau.")
        try:
            model = getattr(request.app.state, "kidney_ct_research_model", None)
            if model is None:
                try:
                    model = await run_in_threadpool(load_kidney_ct_research_model)
                except Exception as exc:
                    logger.error("Không nạp được model nghiên cứu thận CT: %s", exc)
                    raise HTTPException(
                        status_code=503,
                        detail="Model nghiên cứu thận CT chưa sẵn sàng; kiểm tra checkpoint và extra Keras.",
                    ) from exc
                request.app.state.kidney_ct_research_model = model
            try:
                result = await run_in_threadpool(predict_kidney_ct_slice, image, model=model)
            except Exception as exc:
                logger.error("Inference model nghiên cứu thận CT thất bại: %s", exc)
                raise HTTPException(status_code=500, detail="Không chạy được model nghiên cứu thận CT.") from exc
        finally:
            ANALYSIS_SEMAPHORE.release()

        return {
            "ok": True,
            "model": "Kidney Tumor EfficientNetB4",
            "target": "kidney",
            "modality": "ct",
            "result": asdict(result),
            "research_only": True,
            "clinical_validation": False,
        }

    @app.post("/api/research/lung-ct", dependencies=[STAFF_REQUIRED])
    async def research_lung_ct(request: Request):
        """Run the quarantined lung CT slice classifier outside clinical inference."""
        raw_length = request.headers.get("content-length")
        if raw_length is None:
            raise HTTPException(status_code=411, detail="Cần Content-Length để giới hạn dung lượng tải lên.")
        try:
            content_length = int(raw_length)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Content-Length không hợp lệ.") from exc
        if content_length > MAX_RESEARCH_IMAGE_BYTES + MAX_FORM_BYTES:
            raise HTTPException(status_code=413, detail="Ảnh nghiên cứu vượt quá 20 MB.")

        form = await request.form(max_files=1, max_fields=1)
        try:
            uploaded = form.get("file")
            if not isinstance(uploaded, UploadFile) or not uploaded.filename:
                raise HTTPException(status_code=400, detail="Cần gửi một ảnh CT lát cắt 2D trong trường `file`.")
            payload = await uploaded.read(MAX_RESEARCH_IMAGE_BYTES + 1)
            if len(payload) > MAX_RESEARCH_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="Ảnh nghiên cứu vượt quá 20 MB.")
            try:
                with Image.open(BytesIO(payload)) as decoded:
                    if decoded.format not in {"JPEG", "PNG", "BMP", "WEBP", "TIFF"}:
                        raise HTTPException(status_code=400, detail="Chỉ nhận ảnh JPEG, PNG, BMP, WebP hoặc TIFF.")
                    if getattr(decoded, "n_frames", 1) != 1:
                        raise HTTPException(status_code=400, detail="Chỉ nhận ảnh đơn khung 2D, không nhận ảnh động hoặc TIFF nhiều trang.")
                    if decoded.width * decoded.height > MAX_RESEARCH_IMAGE_PIXELS:
                        raise HTTPException(status_code=413, detail="Ảnh vượt giới hạn 40 megapixel.")
                    decoded.load()
                    image = decoded.copy()
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
                raise HTTPException(status_code=400, detail="Tệp không phải ảnh 2D hợp lệ; DICOM và volume không được hỗ trợ ở endpoint này.") from exc
        finally:
            await form.close()

        if not ANALYSIS_SEMAPHORE.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="Hệ thống đang xử lý một yêu cầu khác. Vui lòng thử lại sau.")
        try:
            model = getattr(request.app.state, "lung_ct_research_model", None)
            if model is None:
                try:
                    model = await run_in_threadpool(load_lung_ct_research_model)
                except Exception as exc:
                    logger.error("Không nạp được model nghiên cứu phổi CT: %s", exc)
                    raise HTTPException(
                        status_code=503,
                        detail="Model nghiên cứu phổi CT chưa sẵn sàng; kiểm tra checkpoint và SHA-256.",
                    ) from exc
                request.app.state.lung_ct_research_model = model
            try:
                result = await run_in_threadpool(predict_lung_ct_slice, image, model=model)
            except Exception as exc:
                logger.error("Inference model nghiên cứu phổi CT thất bại: %s", exc)
                raise HTTPException(status_code=500, detail="Không chạy được model nghiên cứu phổi CT.") from exc
        finally:
            ANALYSIS_SEMAPHORE.release()

        return {
            "ok": True,
            "model": "EfficientNet Lung CT Cancer Subtyping",
            "target": "lung",
            "modality": "ct",
            "result": asdict(result),
            "research_only": True,
            "clinical_validation": False,
        }

    @app.post("/api/research/lung-ct-3d-nodule", dependencies=[STAFF_REQUIRED])
    async def research_lung_ct_3d_nodule(request: Request):
        """Classify one supplied 3D CT nodule patch outside clinical inference."""
        raw_length = request.headers.get("content-length")
        if raw_length is None:
            raise HTTPException(status_code=411, detail="Cần Content-Length để giới hạn dung lượng tải lên.")
        try:
            content_length = int(raw_length)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Content-Length không hợp lệ.") from exc
        if content_length > MAX_LUNG_CT_3D_PATCH_BYTES + MAX_FORM_BYTES:
            raise HTTPException(status_code=413, detail="Patch CT nghiên cứu vượt quá 64 MB.")

        form = await request.form(max_files=1, max_fields=1)
        temp_dir = Path(tempfile.mkdtemp(prefix="oncovision-sws-lung-"))
        form_closed = False
        try:
            uploaded = form.get("file")
            if not isinstance(uploaded, UploadFile) or not uploaded.filename:
                raise HTTPException(status_code=400, detail="Cần gửi một patch nốt CT 3D NIfTI trong trường `file`.")
            lower_name = uploaded.filename.lower()
            if not lower_name.endswith((".nii", ".nii.gz")):
                raise HTTPException(status_code=400, detail="Chỉ nhận patch NIfTI (.nii hoặc .nii.gz), không nhận DICOM.")

            suffix = ".nii.gz" if lower_name.endswith(".nii.gz") else ".nii"
            input_path = temp_dir / f"nodule_patch{suffix}"
            uploaded_size = 0
            with input_path.open("wb") as destination:
                while chunk := await uploaded.read(1024 * 1024):
                    uploaded_size += len(chunk)
                    if uploaded_size > MAX_LUNG_CT_3D_PATCH_BYTES:
                        raise HTTPException(status_code=413, detail="Patch CT nghiên cứu vượt quá 64 MB.")
                    destination.write(chunk)
            await form.close()
            form_closed = True

            try:
                await run_in_threadpool(
                    validate_lung_ct_nodule_patch,
                    input_path,
                    max_voxels=MAX_LUNG_CT_3D_PATCH_VOXELS,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            if not ANALYSIS_SEMAPHORE.acquire(blocking=False):
                raise HTTPException(status_code=429, detail="Hệ thống đang xử lý một yêu cầu khác. Vui lòng thử lại sau.")
            try:
                model = getattr(request.app.state, "lung_ct_3d_research_model", None)
                if model is None:
                    try:
                        model = await run_in_threadpool(load_lung_ct_3d_research_model)
                    except Exception as exc:
                        logger.error("Không nạp được model SWS++ nghiên cứu phổi CT 3D: %s", exc)
                        raise HTTPException(
                            status_code=503,
                            detail="Model SWS++ chưa sẵn sàng; kiểm tra checkpoint, SHA-256 và extra MONAI.",
                        ) from exc
                    request.app.state.lung_ct_3d_research_model = model
                try:
                    result = await run_in_threadpool(predict_lung_ct_nodule_patch, input_path, model=model)
                except Exception as exc:
                    logger.error("Inference model SWS++ nghiên cứu phổi CT 3D thất bại: %s", exc)
                    raise HTTPException(status_code=500, detail="Không chạy được model SWS++ nghiên cứu phổi CT 3D.") from exc
            finally:
                ANALYSIS_SEMAPHORE.release()

            return {
                "ok": True,
                "model": "ResNet50-SWS++ Fold1",
                "target": "lung",
                "modality": "ct_3d_nodule_patch",
                "result": asdict(result),
                "research_only": True,
                "clinical_validation": False,
            }
        finally:
            if not form_closed:
                await form.close()
            shutil.rmtree(temp_dir, ignore_errors=True)

    @app.post("/api/research/renal-net-mri", dependencies=[STAFF_REQUIRED])
    async def research_renal_net_mri(request: Request):
        """Run quarantined Renal-Net MRI segmentation outside clinical inference."""
        raw_length = request.headers.get("content-length")
        if raw_length is None:
            raise HTTPException(status_code=411, detail="Cần Content-Length để giới hạn dung lượng tải lên.")
        try:
            content_length = int(raw_length)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Content-Length không hợp lệ.") from exc
        if content_length > MAX_RESEARCH_VOLUME_BYTES + MAX_FORM_BYTES:
            raise HTTPException(status_code=413, detail="Volume nghiên cứu vượt quá 512 MB.")

        form = await request.form(max_files=1, max_fields=1)
        form_closed = False
        keep_temp_dir = False
        temp_dir = Path(tempfile.mkdtemp(prefix="oncovision-renalnet-"))
        try:
            uploaded = form.get("file")
            sequence = form.get("sequence")
            if not isinstance(uploaded, UploadFile) or not uploaded.filename:
                raise HTTPException(status_code=400, detail="Cần gửi một volume MRI trong trường `file`.")
            if not isinstance(sequence, str) or sequence.strip().lower() not in {"t1", "t2"}:
                raise HTTPException(status_code=400, detail="Cần khai báo `sequence` là `t1` hoặc `t2`.")
            lower_name = uploaded.filename.lower()
            if not lower_name.endswith((".nii", ".nii.gz", ".mha")):
                raise HTTPException(status_code=400, detail="Chỉ nhận volume NIfTI (.nii/.nii.gz) hoặc MetaImage (.mha).")

            suffix = ".nii.gz" if lower_name.endswith(".nii.gz") else Path(lower_name).suffix
            input_path = temp_dir / f"input{suffix}"
            output_path = temp_dir / "renalnet_mask.nii.gz"
            uploaded_size = 0
            with input_path.open("wb") as destination:
                while chunk := await uploaded.read(1024 * 1024):
                    uploaded_size += len(chunk)
                    if uploaded_size > MAX_RESEARCH_VOLUME_BYTES:
                        raise HTTPException(status_code=413, detail="Volume nghiên cứu vượt quá 512 MB.")
                    destination.write(chunk)
            await form.close()
            form_closed = True

            try:
                await run_in_threadpool(
                    validate_renal_net_mri_volume,
                    input_path,
                    max_voxels=MAX_RESEARCH_VOLUME_VOXELS,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.error("Không kiểm tra được volume MRI cho Renal-Net: %s", exc)
                raise HTTPException(status_code=400, detail="Tệp không phải volume MRI 3D hợp lệ.") from exc

            if not ANALYSIS_SEMAPHORE.acquire(blocking=False):
                raise HTTPException(status_code=429, detail="Hệ thống đang xử lý một yêu cầu khác. Vui lòng thử lại sau.")
            try:
                result = await run_in_threadpool(
                    predict_renal_net_mri,
                    input_path,
                    output_path,
                    sequence=sequence,
                )
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                logger.error("Renal-Net MRI chưa sẵn sàng hoặc không chạy được: %s", exc)
                raise HTTPException(
                    status_code=503,
                    detail="Renal-Net MRI chưa sẵn sàng; kiểm tra archive/checkpoint và extra renal-net-research.",
                ) from exc
            except Exception as exc:
                logger.error("Inference Renal-Net MRI thất bại: %s", exc)
                raise HTTPException(status_code=500, detail="Không chạy được inference Renal-Net MRI.") from exc
            finally:
                ANALYSIS_SEMAPHORE.release()

            keep_temp_dir = True
            return FileResponse(
                output_path,
                media_type="application/gzip",
                filename="renalnet_research_mask.nii.gz",
                headers={
                    "X-Model-Name": "Renal-Net MRI",
                    "X-Target": "kidney",
                    "X-Modality": "MRI",
                    "X-RenalNet-Sequence": result.sequence,
                    "X-RenalNet-Kidney-Voxels": str(result.kidney_voxels),
                    "X-RenalNet-Mass-Voxels": str(result.renal_mass_voxels),
                    "X-RenalNet-Mass-Volume-ML": f"{result.renal_mass_volume_ml:.6f}",
                    "X-Research-Only": "true",
                    "X-Clinical-Validation": "false",
                },
                background=BackgroundTask(shutil.rmtree, temp_dir, ignore_errors=True),
            )
        finally:
            if not form_closed:
                await form.close()
            if not keep_temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)

    @app.post("/api/research/prostate-provicnet", dependencies=[STAFF_REQUIRED])
    async def research_prostate_provicnet(request: Request):
        """Run quarantined ProViCNet MRI/TRUS segmentation outside clinical inference."""
        raw_length = request.headers.get("content-length")
        if raw_length is None:
            raise HTTPException(status_code=411, detail="Cần Content-Length để giới hạn dung lượng tải lên.")
        try:
            content_length = int(raw_length)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Content-Length không hợp lệ.") from exc
        if content_length > MAX_PROVICNET_UPLOAD_BYTES + MAX_FORM_BYTES:
            raise HTTPException(status_code=413, detail="Tổng dung lượng volume ProViCNet vượt quá 512 MB.")

        form = await request.form(max_files=4, max_fields=5)
        form_closed = False
        keep_temp_dir = False
        temp_dir = Path(tempfile.mkdtemp(prefix="oncovision-provicnet-"))
        try:
            modality = form.get("modality")
            if not isinstance(modality, str) or modality.strip().lower() not in {"mri", "trus"}:
                raise HTTPException(status_code=400, detail="Cần khai báo `modality` là `mri` hoặc `trus`.")
            modality = modality.strip().lower()
            field_names = ("t2", "adc", "dwi", "gland_mask") if modality == "mri" else ("trus", "gland_mask")
            if (
                set(form.keys()) != {"modality", *field_names}
                or len(form.getlist("modality")) != 1
                or any(len(form.getlist(name)) != 1 for name in field_names)
            ):
                raise HTTPException(status_code=400, detail="Các trường upload không khớp modality ProViCNet.")

            paths: dict[str, Path] = {}
            uploaded_size = 0
            for name in field_names:
                uploaded = form.get(name)
                if not isinstance(uploaded, UploadFile) or not uploaded.filename:
                    raise HTTPException(status_code=400, detail=f"Cần gửi volume NIfTI trong trường `{name}`.")
                filename = uploaded.filename.replace("\\", "/").rsplit("/", 1)[-1].lower()
                if not filename.endswith((".nii", ".nii.gz")):
                    raise HTTPException(status_code=400, detail="ProViCNet chỉ nhận volume NIfTI (.nii/.nii.gz).")
                suffix = ".nii.gz" if filename.endswith(".nii.gz") else ".nii"
                destination = temp_dir / f"{name}{suffix}"
                with destination.open("wb") as output:
                    while chunk := await uploaded.read(1024 * 1024):
                        uploaded_size += len(chunk)
                        if uploaded_size > MAX_PROVICNET_UPLOAD_BYTES:
                            raise HTTPException(status_code=413, detail="Tổng dung lượng volume ProViCNet vượt quá 512 MB.")
                        output.write(chunk)
                paths[name] = destination

            await form.close()
            form_closed = True
            validator = validate_provicnet_mri_inputs if modality == "mri" else validate_provicnet_trus_inputs
            try:
                await run_in_threadpool(validator, paths, max_voxels=PROVICNET_MAX_VOLUME_VOXELS)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.error("Không kiểm tra được input ProViCNet: %s", exc)
                raise HTTPException(status_code=400, detail="Tệp không phải volume ProViCNet hợp lệ.") from exc

            if not ANALYSIS_SEMAPHORE.acquire(blocking=False):
                raise HTTPException(status_code=429, detail="Hệ thống đang xử lý một yêu cầu khác. Vui lòng thử lại sau.")
            output_path = temp_dir / "provicnet_research_mask.nii.gz"
            try:
                result = await run_in_threadpool(predict_provicnet, modality, paths, output_path)
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                logger.error("ProViCNet research chưa sẵn sàng hoặc không chạy được: %s", exc)
                raise HTTPException(
                    status_code=503,
                    detail="ProViCNet research chưa sẵn sàng; kiểm tra checkpoint, source pinned và dependencies upstream.",
                ) from exc
            except Exception as exc:
                logger.error("Inference ProViCNet thất bại: %s", exc)
                raise HTTPException(status_code=500, detail="Không chạy được inference ProViCNet research.") from exc
            finally:
                ANALYSIS_SEMAPHORE.release()

            keep_temp_dir = True
            return FileResponse(
                result.output_path,
                media_type="application/gzip",
                filename=f"provicnet_{modality}_research_mask.nii.gz",
                headers={
                    "X-Model-Name": "ProViCNet",
                    "X-Target": "prostate",
                    "X-Modality": modality.upper(),
                    "X-ProViCNet-Class-Labels": "background,prostate_gland,cancer",
                    "X-ProViCNet-Voxel-Counts": json.dumps(result.voxel_counts, separators=(",", ":")),
                    "X-Research-Only": "true",
                    "X-Clinical-Validation": "false",
                },
                background=BackgroundTask(shutil.rmtree, temp_dir, ignore_errors=True),
            )
        finally:
            if not form_closed:
                await form.close()
            if not keep_temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)
