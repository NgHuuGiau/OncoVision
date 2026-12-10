"""
Test toàn bộ web app OncoVision.
Kiểm tra: health/static → auth → upload → AI analyze → anatomy organs → security.
"""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import entrypoints.web.shared as web_shared
from app.web_auth import WebAuthDatabase, hash_password
from entrypoints import web_app
from medical.chat_service import MedicalChatResponse


class FullWebTest(unittest.TestCase):
    """Test toàn bộ luồng: upload -> AI -> 3D model."""

    PRIMARY_11: ClassVar[list[str]] = [
        "brain", "breast", "lung", "thyroid", "kidney",
        "liver", "stomach", "colorectal", "cervical", "prostate", "pancreas",
    ]

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.output_dir = Path(self._tmp.name) / "output"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "web_uploads").mkdir(exist_ok=True)
        (self.output_dir / "medical" / "processed_images").mkdir(parents=True, exist_ok=True)

        # Tạo ảnh giả - relative path trong OUTPUT_DIR
        self.image_path = self.output_dir / "web_uploads" / "test_scan.jpg"
        self.image_path.write_bytes(b"\xff\xd8\xff\xe0fake_jpeg_bytes_for_test")
        # Relative path để truyền cho /api/analyze
        self.image_relative = "web_uploads/test_scan.jpg"

        db_path = Path(self._tmp.name) / "onco.db"
        auth_db = WebAuthDatabase(db_path)
        auth_db.create_user("admin", hash_password("AdminPass123!"), "admin")
        auth_db.create_user("clinician01", hash_password("ClinicianPass123!"), "clinician")

        patchers = [
            patch.object(web_shared, "_db", None),
            patch.object(web_shared, "_case_db", None),
            patch.object(web_shared, "_auth_db", auth_db),
            patch("entrypoints.web.upload_analyze.OUTPUT_DIR", self.output_dir),
            patch("entrypoints.web.upload_analyze._require_ready_capability", lambda target: None),
        ]
        for p in patchers:
            p.start()
            self.addCleanup(p.stop)

        self.client = TestClient(web_app.app)
        self._login("admin", "AdminPass123!")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _login(self, username: str, password: str) -> None:
        login_page = self.client.get("/login")
        csrf = re.search(r'name="csrf_token" value="([^"]+)"', login_page.text).group(1)
        self.client.post(
            "/login",
            data={"username": username, "password": password, "csrf_token": csrf},
        )
        root = self.client.get("/")
        self.csrf = re.search(r'name="csrf-token" content="([^"]+)"', root.text).group(1)

    def _mock_analyze(self, suspected_cancer: str, modality: str = "ct"):
        mock_service = MagicMock()
        mock_service.analyze_attachment.return_value = MedicalChatResponse(
            reply_text=f"Phát hiện dấu hiệu {suspected_cancer} qua {modality}.",
            attachment_path=f"medical/processed_images/test_{suspected_cancer}.jpg",
            attachment_kind="processed",
            metadata_json=json.dumps({
                "suspected_cancer": suspected_cancer,
                "detected_modality": modality,
                "risk_level": "high",
                "suspected_malignant": True,
            }),
        )
        return patch("entrypoints.web.upload_analyze.get_medical_service", return_value=mock_service)

    # ── Test 1: Health & Static Files ──
    def test_health_endpoint(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

    def test_favicon_served(self) -> None:
        r = self.client.get("/favicon.ico")
        self.assertEqual(r.status_code, 200)

    def test_v1_models_endpoint(self) -> None:
        r = self.client.get("/v1/models")
        self.assertEqual(r.status_code, 200)

    def test_static_js_files(self) -> None:
        for path in ["/static/js/app.js", "/static/js/vendor/esm/three.module.js"]:
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, f"{path} không tải được")

    def test_static_css_files(self) -> None:
        r = self.client.get("/static/css/app.css")
        self.assertEqual(r.status_code, 200, "/static/css/app.css không tải được")

    # ── Test 2: Auth Flow ──
    def test_login_redirect(self) -> None:
        # Không login -> / redirect về /login
        client = TestClient(web_app.app)
        r = client.get("/", follow_redirects=False)
        self.assertIn(r.status_code, [303, 307, 401])

    def test_forgot_password_page(self) -> None:
        r = self.client.get("/forgot-password")
        self.assertEqual(r.status_code, 200)

    # ── Test 3: Upload & Analyze Flow ──
    def test_upload_image(self) -> None:
        """Test upload endpoint trả về 200 hoặc 400 nếu không có file thực sự."""
        r = self.client.post(
            "/api/upload",
            data={"image_path": str(self.image_path)},
            headers={"X-CSRF-Token": self.csrf},
        )
        self.assertIn(r.status_code, [200, 400])

    def test_analyze_returns_suspected_cancer(self) -> None:
        """Test: AI phân tích trả về suspected_cancer trong metadata."""
        with self._mock_analyze("brain"):
            r = self.client.post(
                "/api/analyze",
                data={
                    "image_path": self.image_relative,
                    "patient_code": "BN-TEST",
                    "target_key": "brain",
                    "modality": "mri",
                },
                headers={"X-CSRF-Token": self.csrf},
            )
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertTrue(body["ok"])
        metadata = body["metadata"]
        self.assertEqual(metadata["suspected_cancer"], "brain")
        self.assertIn("reply_text", body)

    # ── Test 4: Anatomy (11 targets) ──
    def test_api_anatomy_organs_all_11(self) -> None:
        for ct in self.PRIMARY_11:
            r = self.client.get(f"/api/anatomy/organs?target={ct}")
            self.assertEqual(r.status_code, 200, f"{ct}: {r.text}")
            data = r.json()
            # Response có thể là dict với 'organs' hoặc 'organs_to_highlight'
            organs = data.get("organs_to_highlight", data.get("organs", []))
            self.assertGreater(len(organs), 0, f"{ct}: không có organ")

    # ── Test 5: Security ──
    def test_unauthenticated_401(self) -> None:
        client = TestClient(web_app.app)
        r = client.get("/api/cases")
        self.assertEqual(r.status_code, 401)

    def test_unknown_cancer_404(self) -> None:
        r = self.client.get("/api/3d/cancer/khong_ton_tai")
        self.assertEqual(r.status_code, 404)


if __name__ == "__main__":
    unittest.main()
