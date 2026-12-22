"""
Test toàn bộ web app OncoVision.
Kiểm tra: health/static → auth → upload → AI analyze → anatomy organs → security.
"""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from typing import ClassVar
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

import entrypoints.web.shared as web_shared
from app.web_auth import WebAuthDatabase, hash_password
from entrypoints import web_app
from medical.chat_service import MedicalChatResponse
from medical.kidney_ct_research import KidneyCTResearchResult
from medical.lung_ct_research import LungCTResearchResult
from medical.prostate_provicnet_research import ProViCNetResearchResult
from medical.renal_net_research import RenalNetResearchResult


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
            patch.object(web_shared, "CHAT_HISTORY_DB_PATH", db_path),
            patch("entrypoints.web.upload_analyze.OUTPUT_DIR", self.output_dir),
            patch("entrypoints.web.upload_analyze._require_ready_capability", lambda target: None),
        ]
        for p in patchers:
            p.start()
            self.addCleanup(p.stop)

        self.client = TestClient(web_app.app)
        self.client.app.state.kidney_ct_research_model = None
        self.client.app.state.lung_ct_research_model = None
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

    def test_research_kidney_ct_endpoint_runs_separate_model_and_marks_research_only(self) -> None:
        image_buffer = BytesIO()
        Image.new("RGB", (64, 64), color=(90, 90, 90)).save(image_buffer, format="PNG")
        model = object()
        expected = KidneyCTResearchResult(
            predicted_class="Tumor",
            score=0.4,
            scores={"Cyst": 0.1, "Normal": 0.2, "Stone": 0.3, "Tumor": 0.4},
        )
        self.client.app.state.kidney_ct_research_model = None
        with (
            patch("entrypoints.web.upload_analyze.load_kidney_ct_research_model", return_value=model) as load_model,
            patch("entrypoints.web.upload_analyze.predict_kidney_ct_slice", return_value=expected) as predict,
        ):
            response = self.client.post(
                "/api/research/kidney-ct",
                files={"file": ("slice.png", image_buffer.getvalue(), "image/png")},
                headers={"X-CSRF-Token": self.csrf},
            )

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["target"], "kidney")
        self.assertEqual(body["modality"], "ct")
        self.assertTrue(body["research_only"])
        self.assertFalse(body["clinical_validation"])
        self.assertEqual(body["result"]["predicted_class"], "Tumor")
        self.assertFalse(body["result"]["clinical_validation"])
        load_model.assert_called_once_with()
        predict.assert_called_once()
        self.assertIs(predict.call_args.kwargs["model"], model)
        self.client.app.state.kidney_ct_research_model = None

    def test_research_kidney_ct_endpoint_rejects_non_raster_input_before_loading_model(self) -> None:
        self.client.app.state.kidney_ct_research_model = None
        with patch("entrypoints.web.upload_analyze.load_kidney_ct_research_model") as load_model:
            response = self.client.post(
                "/api/research/kidney-ct",
                files={"file": ("scan.dcm", b"DICM-not-a-raster-image", "application/dicom")},
                headers={"X-CSRF-Token": self.csrf},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("DICOM", response.json()["detail"])
        load_model.assert_not_called()

    def test_research_kidney_ct_endpoint_reports_missing_model_dependency(self) -> None:
        image_buffer = BytesIO()
        Image.new("RGB", (32, 32), color=(90, 90, 90)).save(image_buffer, format="PNG")
        self.client.app.state.kidney_ct_research_model = None
        with patch(
            "entrypoints.web.upload_analyze.load_kidney_ct_research_model",
            side_effect=RuntimeError("Keras unavailable"),
        ):
            response = self.client.post(
                "/api/research/kidney-ct",
                files={"file": ("slice.png", image_buffer.getvalue(), "image/png")},
                headers={"X-CSRF-Token": self.csrf},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("chưa sẵn sàng", response.json()["detail"])

    def test_research_lung_ct_endpoint_runs_separate_model_and_marks_research_only(self) -> None:
        image_buffer = BytesIO()
        Image.new("RGB", (64, 64), color=(90, 90, 90)).save(image_buffer, format="PNG")
        model = object()
        expected = LungCTResearchResult(
            predicted_class="adenocarcinoma",
            score=0.7,
            scores={
                "adenocarcinoma": 0.7,
                "large.cell.carcinoma": 0.1,
                "normal": 0.1,
                "squamous.cell.carcinoma": 0.1,
            },
        )
        with (
            patch("entrypoints.web.upload_analyze.load_lung_ct_research_model", return_value=model) as load_model,
            patch("entrypoints.web.upload_analyze.predict_lung_ct_slice", return_value=expected) as predict,
        ):
            response = self.client.post(
                "/api/research/lung-ct",
                files={"file": ("slice.png", image_buffer.getvalue(), "image/png")},
                headers={"X-CSRF-Token": self.csrf},
            )

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["target"], "lung")
        self.assertEqual(body["modality"], "ct")
        self.assertTrue(body["research_only"])
        self.assertFalse(body["clinical_validation"])
        self.assertEqual(body["result"]["predicted_class"], "adenocarcinoma")
        self.assertIn("0.60", body["result"]["disclaimer"])
        load_model.assert_called_once_with()
        predict.assert_called_once()
        self.assertIs(predict.call_args.kwargs["model"], model)

    def test_research_lung_ct_endpoint_rejects_dicom_before_model_loading(self) -> None:
        self.client.app.state.lung_ct_research_model = None
        with patch("entrypoints.web.upload_analyze.load_lung_ct_research_model") as load_model:
            response = self.client.post(
                "/api/research/lung-ct",
                files={"file": ("scan.dcm", b"DICM-not-a-raster-image", "application/dicom")},
                headers={"X-CSRF-Token": self.csrf},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("DICOM", response.json()["detail"])
        load_model.assert_not_called()

    def test_research_lung_ct_endpoint_reports_missing_checkpoint(self) -> None:
        image_buffer = BytesIO()
        Image.new("RGB", (32, 32), color=(90, 90, 90)).save(image_buffer, format="PNG")
        self.client.app.state.lung_ct_research_model = None
        with patch(
            "entrypoints.web.upload_analyze.load_lung_ct_research_model",
            side_effect=FileNotFoundError("missing candidate"),
        ):
            response = self.client.post(
                "/api/research/lung-ct",
                files={"file": ("slice.png", image_buffer.getvalue(), "image/png")},
                headers={"X-CSRF-Token": self.csrf},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("chưa sẵn sàng", response.json()["detail"])

    def test_research_renal_net_endpoint_returns_research_mask_and_metadata_headers(self) -> None:
        import numpy as np
        import SimpleITK as sitk

        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "input.nii.gz"
            sitk.WriteImage(sitk.GetImageFromArray(np.zeros((4, 5, 6), dtype=np.float32)), str(source))

            def predict(input_path, output_path, *, sequence):
                self.assertTrue(Path(input_path).is_file())
                self.assertEqual(sequence, "t2")
                sitk.WriteImage(sitk.GetImageFromArray(np.ones((4, 5, 6), dtype=np.uint8) * 2), str(output_path))
                return RenalNetResearchResult(
                    sequence="T2",
                    kidney_voxels=0,
                    renal_mass_voxels=120,
                    renal_mass_volume_ml=0.12,
                )

            with patch("entrypoints.web.upload_analyze.predict_renal_net_mri", side_effect=predict) as run_model:
                response = self.client.post(
                    "/api/research/renal-net-mri",
                    data={"sequence": "t2"},
                    files={"file": ("kidney.nii.gz", source.read_bytes(), "application/gzip")},
                    headers={"X-CSRF-Token": self.csrf},
                )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["X-Model-Name"], "Renal-Net MRI")
        self.assertEqual(response.headers["X-RenalNet-Sequence"], "T2")
        self.assertEqual(response.headers["X-RenalNet-Mass-Voxels"], "120")
        self.assertEqual(response.headers["X-Research-Only"], "true")
        self.assertEqual(response.headers["X-Clinical-Validation"], "false")
        self.assertTrue(response.content.startswith(b"\x1f\x8b"))
        run_model.assert_called_once()

    def test_research_renal_net_endpoint_rejects_unsupported_file_before_inference(self) -> None:
        with patch("entrypoints.web.upload_analyze.predict_renal_net_mri") as run_model:
            response = self.client.post(
                "/api/research/renal-net-mri",
                data={"sequence": "t1"},
                files={"file": ("scan.dcm", b"DICM-not-a-volume", "application/dicom")},
                headers={"X-CSRF-Token": self.csrf},
            )

        self.assertEqual(response.status_code, 400)
        run_model.assert_not_called()

    def test_research_provicnet_mri_endpoint_returns_research_mask(self) -> None:
        def predict(modality, paths, destination):
            self.assertEqual(modality, "mri")
            self.assertEqual(set(paths), {"t2", "adc", "dwi", "gland_mask"})
            Path(destination).write_bytes(b"compressed-research-mask")
            return ProViCNetResearchResult(
                modality="mri",
                output_path=Path(destination),
                voxel_counts={"background": 10, "prostate_gland": 5, "cancer": 2},
            )

        with (
            patch("entrypoints.web.upload_analyze.validate_provicnet_mri_inputs") as validate,
            patch("entrypoints.web.upload_analyze.predict_provicnet", side_effect=predict) as run_model,
        ):
            response = self.client.post(
                "/api/research/prostate-provicnet",
                data={"modality": "mri"},
                files=[
                    ("t2", ("t2.nii.gz", b"t2-volume", "application/gzip")),
                    ("adc", ("adc.nii.gz", b"adc-volume", "application/gzip")),
                    ("dwi", ("dwi.nii.gz", b"dwi-volume", "application/gzip")),
                    ("gland_mask", ("gland.nii.gz", b"gland-mask", "application/gzip")),
                ],
                headers={"X-CSRF-Token": self.csrf},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["X-Model-Name"], "ProViCNet")
        self.assertEqual(response.headers["X-Target"], "prostate")
        self.assertEqual(response.headers["X-Modality"], "MRI")
        self.assertEqual(response.headers["X-Research-Only"], "true")
        self.assertEqual(response.headers["X-Clinical-Validation"], "false")
        self.assertEqual(response.content, b"compressed-research-mask")
        validate.assert_called_once()
        run_model.assert_called_once()

    def test_research_provicnet_rejects_non_nifti_before_inference(self) -> None:
        with patch("entrypoints.web.upload_analyze.predict_provicnet") as run_model:
            response = self.client.post(
                "/api/research/prostate-provicnet",
                data={"modality": "trus"},
                files=[
                    ("trus", ("scan.png", b"not-a-volume", "image/png")),
                    ("gland_mask", ("gland.nii.gz", b"mask", "application/gzip")),
                ],
                headers={"X-CSRF-Token": self.csrf},
            )

        self.assertEqual(response.status_code, 400)
        run_model.assert_not_called()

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
