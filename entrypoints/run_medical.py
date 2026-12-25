from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root to sys.path when running from entrypoints/
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from utils.env_loader import load_dotenv_file

load_dotenv_file()

from medical.cancer_model_registry import (
    KEY_TO_DIR,
    _file_sha256,
    get_model_catalog_path,
    modality_key,
    probe_runtime_capability,
)
from medical.case_manifest import load_case_manifest
from medical.case_payloads import build_case_export_payload, build_detection_metadata
from medical.classifier import UltralyticsClassifierModel, load_medical_classifier
from medical.cli_helpers import print_medical_status_block
from medical.clinical_validation import (
    build_independent_validation_report,
    plan_binary_validation_sample_size,
)
from medical.cnn_classifier import is_cnn_classifier_path, load_cnn_classifier
from medical.compliance import MEDICAL_DISCLAIMER
from medical.dataset_manifest import split_dataset_by_patient, validate_dataset_manifest
from medical.output_management import _medical_output_directories
from medical.pipeline import MedicalImageAnalyzer
from medical.reporting import export_case_bundle, update_case_report_case_id
from medical.storage import MedicalCaseDatabase
from medical.system_status import get_medical_system_status
from medical.validator import validate_image
from utils.cleanup_utils import cleanup_directories
from utils.entrypoint_common import run_entrypoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OncoVision: phân tích ảnh y khoa và quản lý ca bệnh.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="Phân tích một ảnh y khoa bằng model có sẵn.")
    analyze_source = analyze.add_mutually_exclusive_group(required=True)
    analyze_source.add_argument("--image")
    analyze_source.add_argument("--manifest", help="YAML gồm patient_id, cancer_target, modality và image.")
    analyze.add_argument("--patient-code")
    analyze.add_argument("--target", default=None)
    analyze.add_argument("--modality", default=None)

    validate = subparsers.add_parser("validate-image", help="Kiểm tra ảnh y khoa và nhận diện modality/vùng cơ thể.")
    validate.add_argument("--image", required=True)
    validate.add_argument("--min-confidence", type=float, default=0.70)

    subparsers.add_parser("status", help="Xem trạng thái model suy luận và ca bệnh.")
    subparsers.add_parser("report", help="Xem số ca và tệp kết quả đã lưu.")

    history = subparsers.add_parser("history", help="Xem lịch sử phân tích.")
    history.add_argument("--limit", type=int, default=10)

    detail = subparsers.add_parser("show-case", help="Xem chi tiết một ca bệnh.")
    detail.add_argument("--case-id", type=int, required=True)

    export = subparsers.add_parser("export-case", help="Đóng gói báo cáo và ảnh của một ca bệnh.")
    export.add_argument("--case-id", type=int, required=True)
    export.add_argument("--output-dir", default="output/medical/exports")
    export.add_argument("--pdf", action="store_true")

    delete = subparsers.add_parser("delete-case", help="Xóa một ca khỏi lịch sử.")
    delete.add_argument("--case-id", type=int, required=True)
    delete.add_argument("--delete-files", action="store_true", help="Xóa cả các tệp vật lý liên quan.")

    cleanup = subparsers.add_parser("cleanup-output", help="Dọn tệp kết quả y khoa cũ.")
    cleanup.add_argument("--older-than-days", type=int, default=None)

    backup = subparsers.add_parser("backup-db", help="Sao lưu SQLite onco.db (chat + ca bệnh + tài khoản).")
    backup.add_argument("--keep", type=int, default=7, help="Giữ lại N bản sao lưu mới nhất.")
    cohort = subparsers.add_parser("validate-cohort", help="Tạo báo cáo chỉ số trên cohort độc lập theo bệnh nhân.")
    cohort.add_argument("--csv", required=True, help="CSV gồm patient_id, truth, prediction.")
    cohort.add_argument("--model", required=True)
    cohort.add_argument("--cohort-id", required=True)
    cohort.add_argument("--output", default="output/medical/validation/independent_validation.json")

    plan = subparsers.add_parser("plan-validation", help="Ước lượng cỡ mẫu kiểm định nhị phân.")
    plan.add_argument("--sensitivity", type=float, required=True)
    plan.add_argument("--specificity", type=float, required=True)
    plan.add_argument("--prevalence", type=float, required=True)
    plan.add_argument("--margin", type=float, default=0.05)
    plan.add_argument("--confidence", type=float, default=0.95)
    plan.add_argument("--output")

    dataset = subparsers.add_parser("validate-dataset", help="Kiểm tra manifest dữ liệu, mask và rò rỉ bệnh nhân.")
    dataset.add_argument("--csv", required=True)

    split = subparsers.add_parser("split-dataset", help="Chia train/validation/test cố định theo bệnh nhân.")
    split.add_argument("--csv", required=True)
    split.add_argument("--output", required=True)
    split.add_argument("--train-ratio", type=float, default=0.70)
    split.add_argument("--validation-ratio", type=float, default=0.15)
    split.add_argument("--seed", default="oncovision")

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Đánh giá model classifier trên bộ ảnh có nhãn (thư mục/lớp) — số mức dataset.",
    )
    evaluate.add_argument("--model", required=True, help="Đường dẫn checkpoint .pt.")
    evaluate.add_argument("--data", required=True, help="Thư mục chứa thư mục con theo tên lớp.")
    evaluate.add_argument("--per-class-limit", type=int, default=None, help="Giới hạn số ảnh mỗi lớp.")
    evaluate.add_argument("--output", default=None, help="Lưu JSON báo cáo; bỏ trống thì in ra stdout.")

    evaluate_det = subparsers.add_parser(
        "evaluate-detector",
        help="Đánh giá YOLO detector trên bộ bbox có nhãn (data/images + data/labels, YOLO format).",
    )
    evaluate_det.add_argument("--model", required=True, help="Đường dẫn detector.pt.")
    evaluate_det.add_argument("--data", required=True, help="Thư mục gồm images/ và labels/ (YOLO format).")
    evaluate_det.add_argument("--conf", type=float, default=0.25)
    evaluate_det.add_argument("--iou", type=float, default=0.5, help="Ngưỡng IoU ghép dự đoán và ground truth.")
    evaluate_det.add_argument("--imgsz", type=int, default=640)
    evaluate_det.add_argument("--output", default=None, help="Lưu JSON báo cáo; bỏ trống thì in ra stdout.")

    add_model = subparsers.add_parser(
        "add-model",
        help="Thêm checkpoint vào catalog local: tính hash, nạp thử, đọc nhãn, ghi entry 'chưa kiểm chứng'.",
    )
    add_model.add_argument("--file", required=True, help="Đường dẫn checkpoint (.pt, .pt2, .onnx).")
    add_model.add_argument("--target", required=True, help="Nhóm ung thư (ví dụ: brain, breast, lung).")
    add_model.add_argument(
        "--kind",
        required=True,
        choices=["classifier", "detector", "volume"],
        help="Loại model: classifier, detector, volume.",
    )
    add_model.add_argument("--modality", required=True, help="Modality (ví dụ: mri, ct, xray, ultrasound).")
    add_model.add_argument(
        "--license",
        required=True,
        help="Tên license (phải khác unknown/unverified/unspecified/n/a).",
    )
    add_model.add_argument(
        "--license-evidence",
        required=True,
        help="URL HTTPS tới license/model card.",
    )
    add_model.add_argument(
        "--repo",
        default="local://user",
        help="Nguồn model (mặc định: local://user).",
    )
    add_model.add_argument(
        "--catalog",
        default=None,
        help="Đường dẫn catalog JSON (mặc định: models/model_catalog.local.json qua ONCOVISION_MODEL_CATALOG).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.command == "analyze":
        analyzer = MedicalImageAnalyzer()
        db = MedicalCaseDatabase()
        if args.manifest:
            manifest = load_case_manifest(args.manifest)
            image_path = str(manifest.image)
            patient_code = args.patient_code or manifest.patient_id
            target_key = args.target or manifest.cancer_target
            modality = args.modality or manifest.modality
        else:
            if not args.patient_code:
                print("--patient-code là bắt buộc khi dùng --image.")
                return 2
            if not args.target:
                print("--target là bắt buộc. Ví dụ: --target brain --modality mri")
                return 2
            image_path = args.image
            patient_code = args.patient_code
            target_key = args.target
            modality = args.modality
        try:
            result = analyzer.analyze_image(
                image_path,
                patient_code=patient_code,
                target_key=target_key,
                requested_modality=modality,
            )
        except ValueError as exc:
            message = str(exc)
            error_code, _, error_message = message.partition(": ")
            print(f"Lỗi: [{error_code or 'UNKNOWN_ERROR'}] {error_message or message}")
            print("Vui lòng chọn đúng loại ảnh y khoa được hỗ trợ.")
            return 1
        except Exception as exc:
            print(f"Lỗi phân tích ảnh: {exc}")
            return 1

        case_id = db.save_case(
            patient_code=result.patient_code,
            image_path=str(result.source_image) if result.source_image else "",
            processed_image_path=str(result.processed_image) if result.processed_image else "",
            report_json_path=str(result.report_json_path) if result.report_json_path else "",
            report_md_path=str(result.report_md_path) if result.report_md_path else "",
            suspected_malignant=result.suspected_malignant,
            risk_level=result.risk_level,
            recommendation=result.recommendation,
            metadata=build_detection_metadata(result),
        )
        if result.report_json_path and result.report_md_path:
            update_case_report_case_id(result.report_json_path, result.report_md_path, case_id=case_id)
        print(f"Mã ca bệnh: {case_id}")
        print(f"Mức độ sàng lọc nguy cơ: {result.risk_level}")
        if result.risk_level == "uncertain":
            print("Kết quả chưa đủ tin cậy để đưa ra nhận định.")
        for warning in result.quality_warnings:
            print(f"Cảnh báo chất lượng ảnh: {warning}")
        print(f"Ảnh đã xử lý: {result.processed_image}")
        print(f"Báo cáo JSON: {result.report_json_path}")
        print(f"Báo cáo MD: {result.report_md_path}")
        print(MEDICAL_DISCLAIMER)
        return 0

    if args.command == "validate-image":
        result = validate_image(args.image, min_confidence=args.min_confidence)
        print(f"Trạng thái: {result.status}")
        if result.status != "success":
            print(f"Lỗi: [{result.error_code}] {result.message}")
            return 1
        print(f"Modality: {result.modality} ({result.modality_confidence:.2f})")
        print(f"Vùng cơ thể: {result.body_region} ({result.body_region_confidence:.2f})")
        return 0

    if args.command == "status":
        print_medical_status_block(get_medical_system_status())
        return 0

    if args.command == "report":
        status = get_medical_system_status()
        print(f"Số ca bệnh: {status.case_count}")
        print(f"Báo cáo: {status.report_files} | ảnh chuẩn hóa: {status.normalized_files} | heatmap: {status.overlay_files}")
        return 0

    if args.command == "history":
        for item in MedicalCaseDatabase().list_cases()[: args.limit]:
            print(f"#{item.case_id} | {item.patient_code} | {item.risk_level} | nghi ngờ={item.suspected_malignant} | {item.created_at}")
            print(f"  Ảnh: {item.image_path}")
            print(f"  Báo cáo: {item.report_md_path}")
        return 0

    if args.command == "show-case":
        case = MedicalCaseDatabase().get_case(args.case_id)
        if case is None:
            print(f"Không tìm thấy ca bệnh #{args.case_id}.")
            return 1
        print(f"Ca bệnh #{case.case_id} | Mã bệnh nhân: {case.patient_code} | Thời gian: {case.created_at}")
        print(f"Nguy cơ: {case.risk_level}")
        print(f"Ảnh gốc: {case.image_path}")
        print(f"Ảnh xử lý: {case.processed_image_path}")
        print(f"Báo cáo JSON: {case.report_json_path}")
        print(f"Báo cáo MD: {case.report_md_path}")
        print(f"Metadata: {json.dumps(case.metadata, ensure_ascii=False, indent=2)}")
        return 0

    if args.command == "export-case":
        case = MedicalCaseDatabase().get_case(args.case_id)
        if case is None:
            print(f"Không tìm thấy ca bệnh #{args.case_id}.")
            return 1
        bundle = export_case_bundle(
            build_case_export_payload(case),
            args.output_dir,
            include_files=[
                case.image_path,
                case.processed_image_path,
                case.report_json_path,
                case.report_md_path,
                case.metadata.get("segmentation_mask_path"),
                case.metadata.get("volume_mask_path"),
            ],
            include_pdf=args.pdf,
        )
        print(f"Đã xuất ca bệnh #{case.case_id}: {bundle}")
        return 0

    if args.command == "delete-case":
        db = MedicalCaseDatabase()
        if args.delete_files:
            deleted, deleted_paths = db.delete_case_with_files(args.case_id)
        else:
            deleted, deleted_paths = db.delete_case(args.case_id), []
        if not deleted:
            print(f"Không tìm thấy ca bệnh #{args.case_id}.")
            return 1
        print(f"Đã xóa ca bệnh #{args.case_id}.")
        for path in deleted_paths:
            print(f"Đã xóa tệp: {path}")
        return 0

    if args.command == "cleanup-output":
        summary = cleanup_directories(_medical_output_directories(), older_than_days=args.older_than_days)
        print(f"Đã xóa {summary.removed_files} tệp, {summary.removed_dirs} thư mục rỗng; giải phóng {summary.freed_bytes} byte.")
        return 0

    if args.command == "backup-db":
        import sqlite3
        import time

        from app.chat_ui.paths import CHAT_HISTORY_DB_PATH, PROJECT_ROOT

        backup_dir = PROJECT_ROOT / "output/backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        dest = backup_dir / f"onco_{time.strftime('%Y%m%d_%H%M%S')}.db"
        try:
            src_conn = sqlite3.connect(str(CHAT_HISTORY_DB_PATH))
            try:
                dst_conn = sqlite3.connect(str(dest))
                try:
                    src_conn.backup(dst_conn)
                finally:
                    dst_conn.close()
            finally:
                src_conn.close()
        except Exception as exc:
            print(f"Sao lưu thất bại: {exc}")
            return 1
        keep = max(1, args.keep)
        for old in sorted(backup_dir.glob("onco_*.db"))[: -keep]:
            old.unlink(missing_ok=True)
        print(f"Đã sao lưu: {dest}")
        return 0

    if args.command == "validate-cohort":
        report = build_independent_validation_report(
            args.csv,
            args.model,
            args.output,
            cohort_id=args.cohort_id,
        )
        print(f"Đã tạo báo cáo kiểm định: {report}")
        print("Báo cáo chưa được xem là kiểm định lâm sàng hoàn tất cho tới khi đơn vị độc lập phê duyệt.")
        return 0

    if args.command == "plan-validation":
        plan = plan_binary_validation_sample_size(
            sensitivity=args.sensitivity,
            specificity=args.specificity,
            prevalence=args.prevalence,
            margin=args.margin,
            confidence=args.confidence,
        )
        rendered = json.dumps(plan, ensure_ascii=False, indent=2)
        if args.output:
            destination = Path(args.output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(rendered, encoding="utf-8")
            print(f"Đã lưu kế hoạch cỡ mẫu: {destination}")
        else:
            print(rendered)
        return 0

    if args.command == "validate-dataset":
        audit = validate_dataset_manifest(args.csv)
        print(f"Dòng: {audit.row_count} | Bệnh nhân: {audit.patient_count}")
        for warning in audit.warnings:
            print(f"CẢNH BÁO: {warning}")
        for error in audit.errors:
            print(f"LỖI: {error}")
        return 0 if audit.valid else 1

    if args.command == "split-dataset":
        output = split_dataset_by_patient(
            args.csv,
            args.output,
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            seed=args.seed,
        )
        print(f"Đã chia dataset theo bệnh nhân: {output}")
        return 0

    if args.command == "evaluate":
        from medical.cnn_classifier import load_cnn_classifier
        from medical.model_evaluation import evaluate_classifier

        wrapper = load_cnn_classifier(args.model)
        try:
            evaluation_report = evaluate_classifier(wrapper, args.data, per_class_limit=args.per_class_limit)
        except ValueError as exc:
            print(f"Lỗi: {exc}")
            return 1
        rendered = json.dumps(evaluation_report, ensure_ascii=False, indent=2)
        if args.output:
            destination = Path(args.output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(rendered, encoding="utf-8")
            print(f"Đã lưu báo cáo đánh giá: {destination}")
        else:
            print(rendered)
        print(f"Accuracy: {evaluation_report['accuracy']:.1%} trên {evaluation_report['total']} ảnh | image_size={evaluation_report['image_size']}")
        print(evaluation_report["note"])
        return 0

    if args.command == "evaluate-detector":
        from medical.detector_evaluation import evaluate_detector

        try:
            detector_report = evaluate_detector(
                args.model,
                args.data,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
            )
        except ValueError as exc:
            print(f"Lỗi: {exc}")
            return 1
        except Exception as exc:
            print(f"Không đánh giá được detector: {exc}")
            return 1
        rendered = json.dumps(detector_report, ensure_ascii=False, indent=2)
        if args.output:
            destination = Path(args.output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(rendered, encoding="utf-8")
            print(f"Đã lưu báo cáo đánh giá detector: {destination}")
        else:
            print(rendered)
        print(f"mAP@0.5: {detector_report['map50']:.3f} | mAP@0.5:0.95: {detector_report['map']:.3f} | {detector_report['image_count']} ảnh")
        print(detector_report["note"])
        return 0

    if args.command == "add-model":
        return add_model_command(args)

    return 2


def add_model_command(args) -> int:
    """Thêm checkpoint vào catalog local: tính hash, nạp thử, đọc nhãn, ghi entry 'chưa kiểm chứng'."""
    import json
    from pathlib import Path

    import numpy as np


    source = Path(args.file)
    if not source.is_file():
        print(f"Lỗi: không tìm thấy file {args.file}")
        return 1

    if args.target not in KEY_TO_DIR:
        print(f"Lỗi: target '{args.target}' không hợp lệ.")
        return 1

    if modality_key(args.modality) is None:
        print(f"Lỗi: modality '{args.modality}' không hợp lệ.")
        return 1

    # 1. Tính SHA256
    sha256 = _file_sha256(source)

    # 2. Nạp thử runtime
    ok, reason = probe_runtime_capability(source, args.kind, target=args.target)
    probe_ok = bool(ok)
    if not probe_ok:
        print(f"Cảnh báo: không nạp được model runtime: {reason}")

    # 3. Đọc nhãn từ model
    labels: list[str] = []
    try:
        if args.kind == "detector":
            from ultralytics import YOLO

            model = YOLO(str(source))
            names = getattr(model, "names", None)
            if isinstance(names, dict):
                labels = [str(v) for v in names.values()]
            elif isinstance(names, (list, tuple)):
                labels = [str(v) for v in names]
        elif args.kind == "classifier":
            if is_cnn_classifier_path(source):
                wrapper = load_cnn_classifier(source, use_cache=False)
                labels = [str(v) for v in getattr(wrapper, "class_labels", []) or []]
            else:
                loaded = load_medical_classifier(source)
                if isinstance(loaded, UltralyticsClassifierModel):
                    loaded.predict(np.zeros((320, 320, 3), dtype=np.uint8), top_k=1)
                labels = [str(v) for v in getattr(loaded, "class_labels", []) or []]
    except Exception:
        labels = []

    # 4. Xây dựng entry (chưa kiểm chứng)
    entry = {
        "target": args.target,
        "kind": args.kind,
        "modality": args.modality,
        "repo": args.repo,
        "file": str(source),
        "sha256": sha256,
        "license": args.license,
        "license_evidence": args.license_evidence,
        "labels": labels,
        "evaluation": {
            "dataset": "user-local",
            "modality": args.modality,
            "patient_split": False,
            "metrics": {},
            "report_sha256": "0" * 64,
            "report_url": "",
        },
        "status": "unverified",
        "probe_ok": probe_ok,
    }

    # 5. Đọc/ghi catalog
    catalog_path = Path(args.catalog) if args.catalog else get_model_catalog_path()
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    if catalog_path.is_file():
        try:
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            catalog = {"version": 5, "entries": []}
    else:
        catalog = {"version": 5, "entries": []}

    if not isinstance(catalog, dict):
        catalog = {"version": 5, "entries": []}
    if "entries" not in catalog or not isinstance(catalog["entries"], list):
        catalog["entries"] = []

    # Kiểm tra trùng hash
    for existing in catalog["entries"]:
        if existing.get("sha256") == sha256:
            print(f"Lỗi: checkpoint với hash {sha256} đã có trong catalog.")
            return 1

    catalog["entries"].append(entry)
    catalog_path.write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Đã thêm model vào catalog: {catalog_path}")
    print(f"  target={args.target} kind={args.kind} modality={args.modality}")
    print(f"  sha256={sha256}")
    print(f"  labels={labels}")
    print(
        "  status=unverified (chưa kiểm chứng — cần đơn vị độc lập phê duyệt trước khi dùng lâm sàng)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_entrypoint(main))
