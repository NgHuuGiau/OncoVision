from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from fastapi.testclient import TestClient

import entrypoints.web.shared as web_shared
from app.web_auth import WebAuthDatabase, hash_password
from entrypoints import web_app
from medical.case_payloads import case_detections, case_localization_available
from medical.chat_service import MedicalChatResponse, MedicalChatService
from medical.storage import MedicalCaseDatabase


class CasePayloadTests(unittest.TestCase):
    def test_legacy_placeholder_and_explicit_false_do_not_show_coordinates(self) -> None:
        metadata = {"detections": [{"label": "no_tumor", "bbox": [0, 0, 0, 0]}]}
        self.assertFalse(case_localization_available(metadata))
        metadata["localization_available"] = False
        metadata["detections"][0]["bbox"] = [1, 2, 3, 4]
        self.assertIsNone(case_detections(metadata)[0]["bbox"])


class WebCaseRoutesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        db_path = Path(self._tmp.name) / "onco.db"
        case_db = MedicalCaseDatabase(db_path)
        self.case_db = case_db
        self.case_id = case_db.save_case(
            patient_code="TEST-001",
            image_path="img.png",
            processed_image_path="proc.png",
            report_json_path="r.json",
            report_md_path="r.md",
            suspected_malignant=True,
            risk_level="high",
            recommendation="Theo doi them.",
            metadata={
                "detections": [{"label": "lesion", "confidence": 0.91, "bbox": [1, 2, 3, 4]}],
                "average_confidence": 0.91,
                "model_name": "brain_classifier.pt",
                "quality_warnings": [],
            },
        )
        # Create mock medical service that doesn't load models
        mock_medical_service = MagicMock(spec=MedicalChatService)
        mock_medical_service.check_ready.return_value = Path("demo_mode")
        mock_medical_service.analyze_attachment.return_value = MagicMock(
            reply_text="Mock analysis result",
            attachment_path=None,
            attachment_kind=None,
            metadata_json="{}"
        )

        patcher_db = patch.object(web_shared, "_db", None)
        patcher_case = patch.object(web_shared, "_case_db", case_db)
        patcher_medical = patch.object(web_shared, "_medical_service", mock_medical_service)
        auth_db = WebAuthDatabase(db_path)
        auth_db.create_user("testadmin", hash_password("ValidAdminPass123!"), "admin")
        auth_db.create_user("clinician01", hash_password("ValidClinicianPass123!"), "clinician")
        auth_db.create_user("clinician02", hash_password("OtherClinicianPass123!"), "clinician")
        auth_db.create_user("viewer01", hash_password("ValidViewerPassword123!"), "viewer")
        patcher_auth = patch.object(web_shared, "_auth_db", auth_db)
        patcher_path = patch.object(web_shared, "CHAT_HISTORY_DB_PATH", db_path)
        for p in (patcher_db, patcher_case, patcher_medical, patcher_auth, patcher_path):
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(web_app.app)
        login_page = self.client.get("/login")
        csrf = re.search(r'name="csrf_token" value="([^"]+)"', login_page.text).group(1)
        self.client.post("/login", data={"username": "testadmin", "password": "ValidAdminPass123!", "csrf_token": csrf})
        self.csrf = re.search(r'name="csrf-token" content="([^"]+)"', self.client.get("/").text).group(1)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def login_as(self, username: str, password: str):
        client = TestClient(web_app.app)
        page = client.get("/login")
        csrf = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        client.post("/login", data={"username": username, "password": password, "csrf_token": csrf})
        root = client.get("/")
        token = re.search(r'name="csrf-token" content="([^"]+)"', root.text).group(1)
        return client, token

    def test_list_cases_returns_saved_case(self) -> None:
        resp = self.client.get("/api/cases")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertEqual(len(body["cases"]), 1)
        case = body["cases"][0]
        self.assertEqual(case["case_id"], self.case_id)
        self.assertEqual(case["risk_level"], "high")
        self.assertEqual(case["detections"][0]["label"], "lesion")

    def test_get_case_detail(self) -> None:
        resp = self.client.get(f"/api/cases/{self.case_id}")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["case"]["patient_code"], "TEST-001")

    def test_admin_can_delete_case(self) -> None:
        resp = self.client.delete(f"/api/cases/{self.case_id}", headers={"X-CSRF-Token": self.csrf})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["ok"])
        self.assertEqual(self.client.get(f"/api/cases/{self.case_id}").status_code, 404)

    def test_clinician_cannot_delete_case(self) -> None:
        clinician, csrf = self.login_as("clinician01", "ValidClinicianPass123!")
        resp = clinician.delete(f"/api/cases/{self.case_id}", headers={"X-CSRF-Token": csrf})
        self.assertEqual(resp.status_code, 403)
        self.assertEqual(self.client.get(f"/api/cases/{self.case_id}").status_code, 200)

    def test_case_image_served_when_processed_file_exists(self) -> None:
        output_dir = Path(self._tmp.name) / "output"
        processed = output_dir / "medical" / "processed_images" / "proc.png"
        processed.parent.mkdir(parents=True)
        processed.write_bytes(b"\x89PNG\r\n\x1a\n")
        case_id = self.case_db.save_case(
            patient_code="IMG-001",
            image_path=str(output_dir / "upload.png"),
            processed_image_path=str(processed),
            report_json_path="r.json",
            report_md_path="r.md",
            suspected_malignant=False,
            risk_level="low",
            recommendation="-",
            metadata={},
        )
        with patch("entrypoints.web.cases.OUTPUT_DIR", output_dir):
            resp = self.client.get(f"/api/cases/{case_id}/image")
        self.assertEqual(resp.status_code, 200)

    def test_web_ui_lists_all_targets_and_marks_missing_models(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Ung thư não", response.text)
        self.assertIn("Ung thư thận", response.text)
        self.assertIn("Ung thư tuyến giáp", response.text)
        self.assertIn("model_ready", response.text)
        self.assertIn('id="adminFold"', response.text)
        self.assertIn('id="targetSelect"', response.text)

    def test_analyze_validates_input_before_model_capability(self) -> None:
        # Ghim nguyên nhân gốc: input hỏng trả 400 và không được đụng tới
        # capability check, kể cả khi nhóm bệnh đang thiếu model (503).
        status = Mock(target_capabilities={"brain": {"runtime_ready": False}})
        with patch.object(web_shared, "get_medical_system_status", return_value=status) as status_mock:
            response = self.client.post(
                "/api/analyze",
                data={"image_path": "", "target_key": "brain"},
                headers={"X-CSRF-Token": self.csrf},
            )
        self.assertEqual(response.status_code, 400)
        status_mock.assert_not_called()

    def test_analyze_rejects_target_without_model(self) -> None:
        output_dir = Path(self._tmp.name) / "output"
        output_dir.mkdir(exist_ok=True)
        (output_dir / "scan.png").write_bytes(b"scan")
        # Patch system status để 503 không phụ thuộc model có sẵn trên máy.
        status = Mock(target_capabilities={"thyroid": {"runtime_ready": False}})
        with (
            patch("entrypoints.web.upload_analyze.OUTPUT_DIR", output_dir),
            patch.object(web_shared, "get_medical_system_status", return_value=status),
        ):
            response = self.client.post(
                "/api/analyze",
                data={"image_path": "scan.png", "target_key": "thyroid"},
                headers={"X-CSRF-Token": self.csrf},
            )
        self.assertEqual(response.status_code, 503)

    def test_clinician_analysis_assigns_new_case_to_self(self) -> None:
        clinician, csrf = self.login_as("clinician01", "ValidClinicianPass123!")
        output_dir = Path(self._tmp.name) / "output"
        output_dir.mkdir()
        (output_dir / "scan.png").write_bytes(b"scan")
        service = Mock()
        service.analyze_attachment.return_value = MedicalChatResponse(
            reply_text="Kết quả",
            attachment_path=None,
            attachment_kind=None,
            metadata_json=json.dumps({"medical_case_id": self.case_id}),
        )
        with (
            patch("entrypoints.web.upload_analyze.OUTPUT_DIR", output_dir),
            patch("entrypoints.web.upload_analyze.get_medical_service", return_value=service),
            patch("entrypoints.web.upload_analyze._require_ready_capability", return_value=None),
        ):
            response = clinician.post(
                "/api/analyze",
                data={"image_path": "scan.png", "target_key": "brain"},
                headers={"X-CSRF-Token": csrf},
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(web_shared.get_case_db().get_case(self.case_id).assigned_to, "clinician01")

    def test_analyze_maps_input_errors_to_400(self) -> None:
        clinician, csrf = self.login_as("clinician01", "ValidClinicianPass123!")
        output_dir = Path(self._tmp.name) / "output"
        output_dir.mkdir(exist_ok=True)
        (output_dir / "scan.png").write_bytes(b"scan")
        service = Mock()
        service.analyze_attachment.side_effect = ValueError("TARGET_MISMATCH: Ảnh không khớp.")
        with (
            patch("entrypoints.web.upload_analyze.OUTPUT_DIR", output_dir),
            patch("entrypoints.web.upload_analyze.get_medical_service", return_value=service),
            patch("entrypoints.web.upload_analyze._require_ready_capability", return_value=None),
        ):
            response = clinician.post(
                "/api/analyze",
                data={"image_path": "scan.png", "target_key": "brain"},
                headers={"X-CSRF-Token": csrf},
            )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("Ảnh không khớp", response.json()["detail"])

    def test_analyze_maps_unexpected_errors_to_500(self) -> None:
        clinician, csrf = self.login_as("clinician01", "ValidClinicianPass123!")
        output_dir = Path(self._tmp.name) / "output"
        output_dir.mkdir(exist_ok=True)
        (output_dir / "scan.png").write_bytes(b"scan")
        service = Mock()
        service.analyze_attachment.side_effect = RuntimeError("cuda oom")
        with (
            patch("entrypoints.web.upload_analyze.OUTPUT_DIR", output_dir),
            patch("entrypoints.web.upload_analyze.get_medical_service", return_value=service),
            patch("entrypoints.web.upload_analyze._require_ready_capability", return_value=None),
        ):
            response = clinician.post(
                "/api/analyze",
                data={"image_path": "scan.png", "target_key": "brain"},
                headers={"X-CSRF-Token": csrf},
            )
        self.assertEqual(response.status_code, 500, response.text)

    def test_analyze_missing_target_key_returns_400_vietnamese(self) -> None:
        """Thiếu target_key phải trả 400 tiếng Việt, không phải 422 của FastAPI."""
        clinician, csrf = self.login_as("clinician01", "ValidClinicianPass123!")
        output_dir = Path(self._tmp.name) / "output"
        output_dir.mkdir(exist_ok=True)
        (output_dir / "scan.png").write_bytes(b"scan")
        service = Mock()
        with (
            patch("entrypoints.web.upload_analyze.OUTPUT_DIR", output_dir),
            patch("entrypoints.web.upload_analyze.get_medical_service", return_value=service),
            patch("entrypoints.web.upload_analyze._require_ready_capability", return_value=None),
        ):
            response = clinician.post(
                "/api/analyze",
                data={"image_path": "scan.png"},
                headers={"X-CSRF-Token": csrf},
            )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("Chưa chọn nhóm ung thư", response.json()["detail"])

    def test_get_missing_case_returns_404(self) -> None:
        self.assertEqual(self.client.get("/api/cases/9999").status_code, 404)

    def test_admin_assigns_case_clinician_reviews_and_viewer_uses_code(self) -> None:
        assigned = self.client.post(
            f"/api/cases/{self.case_id}/assign",
            data={"username": "clinician01"},
            headers={"X-CSRF-Token": self.csrf},
        )
        self.assertEqual(assigned.status_code, 200)

        clinician, clinician_csrf = self.login_as("clinician01", "ValidClinicianPass123!")
        clinician_page = clinician.get("/")
        self.assertIn('id="caseList"', clinician_page.text)
        self.assertNotIn('class="app-container"', clinician_page.text)
        cases = clinician.get("/api/cases").json()["cases"]
        self.assertEqual([case["case_id"] for case in cases], [self.case_id])
        self.assertEqual(clinician.get("/api/cases/9999").status_code, 404)
        # Input không hợp lệ luôn trả 400 trước cả khi kiểm tra model.
        self.assertEqual(clinician.post(
            "/api/analyze", data={"image_path": "not-used", "target_key": "brain"}, headers={"X-CSRF-Token": clinician_csrf}
        ).status_code, 400)
        self.assertEqual(clinician.get(f"/api/cases/{self.case_id}/image").status_code, 404)
        submitted = clinician.post(
            f"/api/cases/{self.case_id}/review",
            data={
                "risk_level": "medium",
                "suspected_malignant": "false",
                "recommendation": "Đã được nhân viên rà soát.",
            },
            headers={"X-CSRF-Token": clinician_csrf},
        )
        self.assertEqual(submitted.status_code, 200, submitted.text)
        self.assertEqual(submitted.json()["review_status"], "submitted")
        self.assertNotIn("public_code", submitted.json())
        # Nhân viên không được tự duyệt phát hành.
        self.assertEqual(clinician.post(
            f"/api/cases/{self.case_id}/approve", headers={"X-CSRF-Token": clinician_csrf}
        ).status_code, 403)

        viewer, viewer_csrf = self.login_as("viewer01", "ValidViewerPassword123!")
        viewer_page = viewer.get("/")
        self.assertIn('id="viewerLookupBox"', viewer_page.text)
        self.assertIn('id="publicCodeInput"', viewer_page.text)
        self.assertNotIn('class="app-container"', viewer_page.text)
        # Chưa duyệt + chưa gán TK: người dùng chưa thấy gì.
        self.assertEqual(viewer.get("/api/cases").json()["cases"], [])
        self.assertEqual(viewer.get(f"/api/cases/{self.case_id}").status_code, 403)
        self.assertEqual(viewer.get(f"/api/cases/{self.case_id}/pdf").status_code, 403)
        self.assertEqual(viewer.get("/api/conversations").status_code, 403)
        self.assertEqual(viewer.get("/api/public/cases/AAAAAAAAAA").status_code, 404)

        # Admin duyệt mới phát hành mã tra cứu.
        approved = self.client.post(
            f"/api/cases/{self.case_id}/approve", headers={"X-CSRF-Token": self.csrf}
        )
        self.assertEqual(approved.status_code, 200, approved.text)
        public_code = approved.json()["public_code"]
        self.assertRegex(public_code, r"^[A-Z0-9]{10}$")

        # Chưa gán TK: vẫn chỉ tra được bằng mã.
        self.assertEqual(viewer.get("/api/cases").json()["cases"], [])
        public_result = viewer.get(f"/api/public/cases/{public_code}")
        self.assertEqual(public_result.status_code, 200)
        self.assertEqual(public_result.json()["case"]["recommendation"], "Đã được nhân viên rà soát.")
        self.assertNotIn("image_path", public_result.json()["case"])

        # Admin gán TK: người dùng đăng nhập xem ca của mình.
        linked = self.client.post(
            f"/api/cases/{self.case_id}/link-patient",
            data={"username": "viewer01"},
            headers={"X-CSRF-Token": self.csrf},
        )
        self.assertEqual(linked.status_code, 200, linked.text)
        my_cases = viewer.get("/api/cases").json()["cases"]
        self.assertEqual([case["case_id"] for case in my_cases], [self.case_id])
        self.assertEqual(my_cases[0]["patient_username"], "viewer01")
        self.assertEqual(my_cases[0]["detections"][0]["bbox"], [1, 2, 3, 4])
        self.assertEqual(viewer.get(f"/api/cases/{self.case_id}").status_code, 200)
        with patch("entrypoints.web.cases.OUTPUT_DIR", Path(self._tmp.name)):
            viewer_pdf = viewer.get(f"/api/cases/{self.case_id}/pdf")
        self.assertEqual(viewer_pdf.status_code, 200)
        self.assertEqual(viewer_pdf.headers["content-type"], "application/pdf")

        pdf = Path(self._tmp.name) / "public.pdf"
        pdf.write_bytes(b"%PDF public report")
        with patch("entrypoints.web.cases.export_case_pdf", return_value=pdf) as export:
            public_pdf = viewer.get(f"/api/public/cases/{public_code}/pdf")
        self.assertEqual(public_pdf.status_code, 200)
        self.assertEqual(public_pdf.content, b"%PDF public report")
        self.assertEqual(export.call_args.args[1]["source_image"], "")
        self.assertEqual(export.call_args.args[1]["review_status"], "approved")

        reassigned = self.client.post(
            f"/api/cases/{self.case_id}/assign",
            data={"username": "clinician02"},
            headers={"X-CSRF-Token": self.csrf},
        )
        self.assertEqual(reassigned.status_code, 200)
        self.assertEqual(clinician.get(f"/api/cases/{self.case_id}").status_code, 403)
        self.assertEqual(viewer.get(f"/api/public/cases/{public_code}").status_code, 404)
        self.assertEqual(viewer.get("/api/cases").json()["cases"], [])

    def test_link_patient_requires_approved_case_and_viewer(self) -> None:
        bad_role = self.client.post(
            f"/api/cases/{self.case_id}/link-patient",
            data={"username": "clinician01"},
            headers={"X-CSRF-Token": self.csrf},
        )
        self.assertEqual(bad_role.status_code, 400)
        not_approved = self.client.post(
            f"/api/cases/{self.case_id}/link-patient",
            data={"username": "viewer01"},
            headers={"X-CSRF-Token": self.csrf},
        )
        self.assertEqual(not_approved.status_code, 409)
        missing = self.client.post(
            "/api/cases/9999/link-patient",
            data={"username": "viewer01"},
            headers={"X-CSRF-Token": self.csrf},
        )
        self.assertEqual(missing.status_code, 404)

    def test_clinician_cannot_read_case_assigned_to_another_employee(self) -> None:
        self.assertTrue(web_shared.get_case_db().assign_case(self.case_id, "clinician02"))
        clinician, _ = self.login_as("clinician01", "ValidClinicianPass123!")
        self.assertEqual(clinician.get(f"/api/cases/{self.case_id}").status_code, 403)

    def test_pdf_export_with_reportlab(self) -> None:
        try:
            import reportlab  # noqa: F401
        except ImportError:
            self.skipTest("reportlab not installed")
        with patch("entrypoints.web.cases.OUTPUT_DIR", Path(self._tmp.name)):
            resp = self.client.get(f"/api/cases/{self.case_id}/pdf")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "application/pdf")
        self.assertTrue(resp.content.startswith(b"%PDF"))

    def test_delete_conversation_endpoint_removes_it(self) -> None:
        conv_id = web_shared.get_db().create_conversation(title="To delete", subtitle="S")
        resp = self.client.delete(f"/api/conversations/{conv_id}", headers={"X-CSRF-Token": self.csrf})
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(web_shared.get_db().get_conversation(conv_id))
        missing = self.client.delete(f"/api/conversations/{conv_id}", headers={"X-CSRF-Token": self.csrf})
        self.assertEqual(missing.status_code, 404)

    def test_delete_conversation_requires_admin(self) -> None:
        conv_id = web_shared.get_db().create_conversation(title="Keep", subtitle="S")
        clinician, token = self.login_as("clinician01", "ValidClinicianPass123!")
        resp = clinician.delete(f"/api/conversations/{conv_id}", headers={"X-CSRF-Token": token})
        self.assertEqual(resp.status_code, 403)
        self.assertIsNotNone(web_shared.get_db().get_conversation(conv_id))

    def test_message_endpoint_persists_metadata_json(self) -> None:
        conv_id = web_shared.get_db().create_conversation(title="T", subtitle="S")
        meta = json.dumps({"medical_case_id": self.case_id})
        resp = self.client.post(
            f"/api/conversations/{conv_id}/messages",
            data={"sender": "assistant", "text": "x", "metadata_json": meta},
            headers={"X-CSRF-Token": self.csrf},
        )
        self.assertEqual(resp.status_code, 200)
        conv = web_shared.get_db().get_conversation(conv_id)
        self.assertEqual(conv.messages[0].metadata_json, meta)

    def test_healthz_is_public_for_docker_healthcheck(self) -> None:
        resp = TestClient(web_app.app).get("/healthz")

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})

    def test_static_files_served(self) -> None:
        css_resp = self.client.get("/static/css/app.css")
        self.assertEqual(css_resp.status_code, 200)
        self.assertIn("--bg:", css_resp.text)
        self.assertIn('[data-theme="light"]', css_resp.text)
        self.assertIn(".pacs-grid", css_resp.text)

        js_resp = self.client.get("/static/js/app.js")
        self.assertEqual(js_resp.status_code, 200)
        self.assertIn("settingsBtns", js_resp.text)

        fav_resp = self.client.get("/static/favicon.svg")
        self.assertEqual(fav_resp.status_code, 200)
        self.assertIn("svg", fav_resp.headers.get("content-type", ""))
        root_fav_resp = self.client.get("/favicon.svg")
        self.assertEqual(root_fav_resp.status_code, 200)
        self.assertIn("svg", root_fav_resp.headers.get("content-type", ""))

        auth_css = self.client.get("/static/css/auth.css")
        self.assertEqual(auth_css.status_code, 200)
        self.assertIn('[data-theme="light"]', auth_css.text)

        self.assertRegex(self.client.get("/").text, r'src="/static/js/app\.js\?v=\d+"')

    def test_settings_get_and_post(self) -> None:
        get_resp = self.client.get("/api/settings")
        self.assertEqual(get_resp.status_code, 200)
        self.assertTrue(get_resp.json()["ok"])

        post_resp = self.client.post(
            "/api/settings",
            data={"language": "en", "theme": "dark"},
            headers={"X-CSRF-Token": self.csrf},
        )
        self.assertEqual(post_resp.status_code, 200)
        self.assertTrue(post_resp.json()["ok"])

        get_resp2 = self.client.get("/api/settings")
        self.assertEqual(get_resp2.json()["language"], "en")
        self.assertEqual(get_resp2.json()["theme"], "dark")

    def test_404_error_page_html(self) -> None:
        resp = self.client.get("/nonexistent-page", headers={"accept": "text/html,application/xhtml+xml"})
        self.assertEqual(resp.status_code, 404)
        self.assertIn("404", resp.text)
        self.assertIn("Không tìm thấy", resp.text)
        self.assertIn('/static/css/auth.css', resp.text)
        self.assertIn('href="/"', resp.text)

    def test_404_error_json_for_api(self) -> None:
        resp = self.client.get("/api/nonexistent-route")
        self.assertEqual(resp.status_code, 404)
        body = resp.json()
        self.assertFalse(body.get("ok", True))


if __name__ == "__main__":
    unittest.main()
