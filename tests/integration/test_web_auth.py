from __future__ import annotations

import os
import re
import shutil
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import unquote

from fastapi.testclient import TestClient

import entrypoints.web.shared as web_shared
from app.web_auth import (
    WebAuthDatabase,
    generate_recovery_code,
    hash_password,
    hash_recovery_code,
    verify_password,
)
from entrypoints import web_app
from medical.chat_service import MedicalChatService


class WebAuthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_path = self.root / "onco.db"
        self.auth_db = WebAuthDatabase(self.db_path)
        self.admin_id = self.auth_db.create_user(
            "admin01", hash_password("AdminPassword123!"), "admin",
            hash_recovery_code("ADM123"), "admin@example.com",
        )
        self.viewer_id = self.auth_db.create_user(
            "viewer01", hash_password("ViewerPassword123!"), "viewer",
            hash_recovery_code("VIEW01"), "viewer@example.com",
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

        for name, value in (
            ("_auth_db", self.auth_db),
            ("_db", None),
            ("_case_db", None),
            ("_medical_service", mock_medical_service),
        ):
            patcher = patch.object(web_shared, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher2 = patch.object(web_shared, "CHAT_HISTORY_DB_PATH", self.db_path)
        patcher2.start()
        self.addCleanup(patcher2.stop)
        self.client = TestClient(web_app.app, follow_redirects=False)
        self.csrf = self.login("admin01", "AdminPassword123!")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir.name, ignore_errors=True)

    def login(self, username: str, password: str) -> str:
        page = self.client.get("/login")
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        response = self.client.post(
            "/login",
            data={"username": username, "password": password, "csrf_token": token},
        )
        if response.status_code == 303:
            page = self.client.get("/")
            token = re.search(r'name="csrf-token" content="([^"]+)"', page.text).group(1)
        return token

    def test_password_hash_is_salted_and_verifiable(self) -> None:
        first = hash_password("A-secure-password-123")
        second = hash_password("A-secure-password-123")
        self.assertNotEqual(first, second)
        self.assertTrue(verify_password("A-secure-password-123", first))
        self.assertFalse(verify_password("incorrect-password", first))
        with self.assertRaises(ValueError):
            hash_password("short")

    def test_recovery_codes_are_six_alphanumeric_characters(self) -> None:
        code = generate_recovery_code()
        self.assertRegex(code, r"^[A-Z0-9]{6}$")
        self.assertRegex(code, r"[A-Z]")
        self.assertRegex(code, r"[0-9]")
        with self.assertRaises(ValueError):
            hash_recovery_code("short")

    def test_recovery_code_resets_password_once(self) -> None:
        new_hash = hash_password("NewViewerPassword123!")
        self.assertTrue(self.auth_db.reset_password_with_recovery("viewer01", "view01", new_hash))
        self.assertTrue(self.auth_db.authenticate("viewer01", "NewViewerPassword123!"))
        self.assertFalse(self.auth_db.reset_password_with_recovery("viewer01", "VIEW01", new_hash))

    def test_expired_recovery_code_is_rejected(self) -> None:
        new_hash = hash_password("ExpiredCodePassword123!")
        self.assertFalse(self.auth_db.reset_password_with_recovery(
            "viewer01", "VIEW01", new_hash, now=10**12
        ))

    def test_recovery_requests_are_limited_by_ip_and_account(self) -> None:
        self.assertTrue(self.auth_db.allow_recovery_request(
            "127.0.0.1", "viewer01", now=1000
        ))
        self.assertFalse(self.auth_db.allow_recovery_request(
            "127.0.0.1", "other", now=1001
        ))
        self.assertFalse(self.auth_db.allow_recovery_request(
            "127.0.0.2", "VIEWER01", now=1002
        ))
        self.assertTrue(self.auth_db.allow_recovery_request(
            "127.0.0.1", "viewer01", now=1061
        ))

    def test_auth_database_does_not_seed_a_default_account(self) -> None:
        empty_db = WebAuthDatabase(self.root / "empty.db")
        self.assertEqual(empty_db.list_users(), [])

    def test_crop_endpoint_requires_admin_authentication(self) -> None:
        params = {"image_path": "missing.png", "bbox": "0,0,10,10"}
        anonymous = TestClient(web_app.app, follow_redirects=False)
        unauthenticated = anonymous.get("/api/crop", params=params)
        self.assertEqual(unauthenticated.status_code, 401)

        authorized = self.client.get("/api/crop", params=params)
        self.assertNotEqual(authorized.status_code, 401)
        self.assertEqual(authorized.status_code, 404)

    def test_auth_pages_use_shared_theme_styles(self) -> None:
        anonymous = TestClient(web_app.app, follow_redirects=False)
        for path in ("/login", "/forgot-password"):
            response = anonymous.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertIn('/static/css/auth.css', response.text)
            self.assertIn('<body class="auth-page">', response.text)
        auth_css = anonymous.get("/static/css/auth.css")
        self.assertEqual(auth_css.status_code, 200)
        self.assertIn('[data-theme="light"]', auth_css.text)
        self.assertIn('action="/forgot-password/request"', response.text)
        self.assertNotIn('name="email"', response.text)
        self.assertNotIn('name="username"', response.text.split('action="/forgot-password"')[1])
        admin_page = self.client.get("/admin/users")
        self.assertEqual(admin_page.status_code, 200)
        self.assertIn('/static/css/app.css', admin_page.text)
        self.assertIn('name="email"', admin_page.text)

    def test_auth_database_migrates_legacy_recovery_codes_and_adds_email(self) -> None:
        legacy_path = self.root / "legacy.db"
        conn = sqlite3.connect(legacy_path)
        try:
            conn.execute(
                "CREATE TABLE web_users (id INTEGER PRIMARY KEY, username TEXT, password_hash TEXT, "
                "role TEXT, is_active INTEGER, created_at TIMESTAMP, recovery_code_hash TEXT)"
            )
            conn.execute(
                "INSERT INTO web_users (username, password_hash, role, is_active, recovery_code_hash) "
                "VALUES ('olduser', 'hash', 'viewer', 1, 'legacy-code-hash')"
            )
            conn.commit()
        finally:
            conn.close()
        WebAuthDatabase(legacy_path)
        conn = sqlite3.connect(legacy_path)
        try:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(web_users)")}
        finally:
            conn.close()
        self.assertIn("recovery_code_hash", columns)
        self.assertIn("recovery_code_expires_at", columns)
        self.assertIn("email", columns)
        conn = sqlite3.connect(legacy_path)
        try:
            self.assertIsNone(conn.execute("SELECT recovery_code_hash FROM web_users").fetchone()[0])
        finally:
            conn.close()

    def test_login_is_required_for_patient_apis_and_output_files(self) -> None:
        anonymous = TestClient(web_app.app, follow_redirects=False)
        self.assertEqual(anonymous.get("/api/cases").status_code, 401)
        self.assertEqual(anonymous.get("/output/private.png").status_code, 303)
        redirect = anonymous.get("/")
        self.assertEqual(redirect.status_code, 303)
        self.assertEqual(redirect.headers.get("location"), "/login")
        blocked_upload_dir = self.root / "blocked-uploads"
        with patch.object(web_shared, "WEB_UPLOADS_DIR", blocked_upload_dir):
            response = anonymous.post("/api/upload", files={"file": ("scan.png", b"pixels", "image/png")})
        self.assertEqual(response.status_code, 401)
        self.assertFalse(blocked_upload_dir.exists())

    def test_login_rejects_invalid_password_and_enforces_csrf(self) -> None:
        self.client.post("/logout", headers={"X-CSRF-Token": self.csrf})
        page = self.client.get("/login")
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        bad = self.client.post("/login", data={"username": "admin01", "password": "wrong", "csrf_token": token})
        self.assertEqual(bad.status_code, 401)
        self.assertEqual(self.client.get("/api/cases").status_code, 401)

    def test_login_rejects_invalid_csrf_token(self) -> None:
        anonymous = TestClient(web_app.app, follow_redirects=False)
        page = anonymous.get("/login")
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        response = anonymous.post(
            "/login",
            data={"username": "admin01", "password": "wrong", "csrf_token": f"{token}-invalid"},
        )
        self.assertEqual(response.status_code, 403)
        self.assertFalse(self.auth_db.login_locked("admin01", "testclient"))

    def test_login_route_locks_after_five_failed_attempts(self) -> None:
        anonymous = TestClient(web_app.app, follow_redirects=False)
        for _ in range(5):
            page = anonymous.get("/login")
            token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
            response = anonymous.post(
                "/login",
                data={"username": "admin01", "password": "wrong", "csrf_token": token},
            )
            self.assertEqual(response.status_code, 401)

        page = anonymous.get("/login")
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        locked = anonymous.post(
            "/login",
            data={"username": "admin01", "password": "AdminPassword123!", "csrf_token": token},
        )
        self.assertEqual(locked.status_code, 429)

    def test_authenticated_responses_include_security_headers(self) -> None:
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["x-frame-options"], "DENY")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_forgot_password_page_is_public_and_resets_password(self) -> None:
        self.client.post("/logout", headers={"X-CSRF-Token": self.csrf})
        page = self.client.get("/forgot-password")
        self.assertEqual(page.status_code, 200)
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        with patch.object(web_shared, "send_password_recovery_email") as send_email:
            request = self.client.post("/forgot-password/request", data={
                "csrf_token": token,
                "username": "viewer01",
            })
        self.assertEqual(request.status_code, 303)
        self.assertEqual(request.headers["location"], "/forgot-password?sent=1")
        sent_page = self.client.get(request.headers["location"])
        self.assertIn("Nếu tài khoản và email khớp", sent_page.text)
        self.assertEqual(send_email.call_args.args[:2], ("viewer@example.com", "viewer01"))
        recovery_code = send_email.call_args.args[2]
        self.assertNotIn(recovery_code, sent_page.text)
        conn = sqlite3.connect(self.db_path)
        try:
            stored_hash, expires_at = conn.execute(
                "SELECT recovery_code_hash, recovery_code_expires_at FROM web_users WHERE username = 'viewer01'"
            ).fetchone()
        finally:
            conn.close()
        self.assertNotEqual(stored_hash, recovery_code)
        self.assertGreater(expires_at, time.time())
        response = self.client.post("/forgot-password", data={
            "csrf_token": token,
            "recovery_code": recovery_code,
            "password": "ResetViewerPassword123!",
            "confirm_password": "ResetViewerPassword123!",
        })
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/login?reset=1")
        self.assertTrue(self.auth_db.authenticate("viewer01", "ResetViewerPassword123!"))

    def test_unknown_account_gets_same_response_and_no_email_is_sent(self) -> None:
        self.client.post("/logout", headers={"X-CSRF-Token": self.csrf})
        page = self.client.get("/forgot-password")
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        with patch.object(web_shared, "send_password_recovery_email") as send_email:
            response = self.client.post("/forgot-password/request", data={
                "csrf_token": token, "username": "missing",
            })
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/forgot-password?sent=1")
        send_email.assert_not_called()

    def test_failed_email_delivery_removes_pending_code(self) -> None:
        self.client.post("/logout", headers={"X-CSRF-Token": self.csrf})
        page = self.client.get("/forgot-password")
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        with patch.object(web_shared, "send_password_recovery_email", side_effect=OSError("SMTP unavailable")):
            response = self.client.post("/forgot-password/request", data={
                "csrf_token": token, "username": "viewer01",
            })
        self.assertEqual(response.status_code, 303)
        self.assertFalse(self.auth_db.reset_password_with_recovery(
            "viewer01", "ABC123", hash_password("NotAvailablePassword123!")
        ))

    def test_authenticated_mutations_require_csrf(self) -> None:
        self.assertEqual(self.client.post("/api/settings").status_code, 403)
        response = self.client.post("/api/settings", data={"language": "en", "theme": "light"}, headers={"X-CSRF-Token": self.csrf})
        self.assertEqual(response.status_code, 200)

    def test_viewer_can_read_but_cannot_write(self) -> None:
        self.client.post("/logout", headers={"X-CSRF-Token": self.csrf})
        csrf = self.login("viewer01", "ViewerPassword123!")
        self.assertEqual(self.client.get("/api/cases").status_code, 200)
        page = self.client.get("/")
        self.assertIn('data-role="viewer"', page.text)
        self.assertIn('id="viewerLookupBox"', page.text)
        self.assertIn('id="publicCodeInput"', page.text)
        denied = self.client.post("/api/settings", data={"language": "en", "theme": "light"}, headers={"X-CSRF-Token": csrf})
        self.assertEqual(denied.status_code, 403)
        settings = self.client.post(
            "/api/settings",
            data={"language": "en", "theme": "light"},
            headers={"X-CSRF-Token": csrf},
        )
        self.assertEqual(settings.status_code, 403)
        self.assertEqual(web_shared.get_db().get_setting("language", "vi"), "vi")
        self.assertEqual(self.client.get("/admin/users").status_code, 403)

    def test_admin_can_create_users_and_last_admin_cannot_be_disabled(self) -> None:
        response = self.client.post(
            "/admin/users/create",
            data={
                "csrf_token": self.csrf,
                "username": "newviewer",
                "email": "newviewer@example.com",
                "password": "NewViewerPassword123!",
                "role": "viewer",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("data-recovery-code", response.text)
        users = self.auth_db.list_users()
        new_user = next(user for user in users if user.username == "newviewer")
        self.assertEqual(new_user.role, "viewer")
        self.assertEqual(new_user.email, "newviewer@example.com")

    def test_admin_can_update_email_and_prevent_email_reuse(self) -> None:
        response = self.client.post(f"/admin/users/{self.viewer_id}/update", data={
            "csrf_token": self.csrf, "role": "viewer", "is_active": "1", "email": "new@example.com",
        })
        self.assertEqual(response.status_code, 303)
        self.assertEqual(self.auth_db.get_user(self.viewer_id).email, "new@example.com")
        duplicate = self.client.post(f"/admin/users/{self.viewer_id}/update", data={
            "csrf_token": self.csrf, "role": "viewer", "is_active": "1", "email": "admin@example.com",
        })
        self.assertEqual(duplicate.status_code, 303)
        self.assertIn("Email đã được dùng", unquote(duplicate.headers["location"]))
        response = self.client.post(
            f"/admin/users/{self.admin_id}/update",
            data={"csrf_token": self.csrf, "role": "viewer", "is_active": "0"},
        )
        self.assertEqual(response.status_code, 303)
        self.assertIn("admin cuối cùng", unquote(response.headers["location"]))
        self.assertTrue(self.auth_db.get_user(self.admin_id).is_active)

    def test_disabled_account_loses_access_on_next_request(self) -> None:
        self.client.post("/logout", headers={"X-CSRF-Token": self.csrf})
        self.login("viewer01", "ViewerPassword123!")
        self.auth_db.update_user(self.viewer_id, "viewer", False)
        self.assertEqual(self.client.get("/api/cases").status_code, 401)

    def test_login_lock_expires_after_cooldown(self) -> None:
        now = 100_000.0
        for _ in range(5):
            self.auth_db.record_login_failure("admin01", "127.0.0.1", now=now)
        self.assertTrue(self.auth_db.login_locked("admin01", "127.0.0.1", now=now + 1))
        self.assertFalse(self.auth_db.login_locked("admin01", "127.0.0.1", now=now + 901))

    def test_output_files_are_private_and_path_traversal_is_rejected(self) -> None:
        output_dir = self.root / "output"
        output_dir.mkdir()
        (output_dir / "report.txt").write_text("private report", encoding="utf-8")
        with patch("entrypoints.web.utils_routes.OUTPUT_DIR", output_dir):
            response = self.client.get("/output/report.txt")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.text, "private report")
            self.assertEqual(self.client.get("/output/../onco.db").status_code, 404)

    def test_upload_filename_cannot_escape_upload_directory(self) -> None:
        uploads_dir = self.root / "uploads"
        with (
            patch("entrypoints.web.upload_analyze.WEB_UPLOADS_DIR", uploads_dir),
            patch("medical.dataset.infer_medical_upload_context", return_value=(None, None)),
        ):
            response = self.client.post(
                "/api/upload",
                files={"file": ("../../escape.png", b"\x89PNG\r\n\x1a\n" + b"test image bytes", "image/png")},
                headers={"X-CSRF-Token": self.csrf},
            )
        self.assertEqual(response.status_code, 200)
        stored_path = Path(response.json()["stored_path"])
        self.assertEqual(stored_path.parent, uploads_dir)
        self.assertTrue(stored_path.is_file())


class WebAuthMainTests(unittest.TestCase):
    def test_create_admin_cli_creates_first_admin(self) -> None:
        import sys

        from app import web_auth

        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "onco.db")
            argv = ["web_auth", "create-admin", "--username", "root", "--email", "root@example.com", "--db", db_path]
            with patch.object(sys, "argv", argv), patch("getpass.getpass", side_effect=["ValidAdminPass123!", "ValidAdminPass123!"]):
                self.assertEqual(web_auth.main(), 0)
            users = WebAuthDatabase(db_path).list_users()
            self.assertEqual([(user.username, user.role) for user in users], [("root", "admin")])
            with patch.object(sys, "argv", argv), patch("getpass.getpass", side_effect=["ValidAdminPass123!", "ValidAdminPass123!"]):
                self.assertEqual(web_auth.main(), 1)

    def test_create_admin_cli_rejects_mismatched_password(self) -> None:
        import sys

        from app import web_auth

        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "onco.db")
            argv = ["web_auth", "create-admin", "--username", "root", "--email", "root@example.com", "--db", db_path]
            with patch.object(sys, "argv", argv), patch("getpass.getpass", side_effect=["ValidAdminPass123!", "DifferentPass123!"]):
                self.assertEqual(web_auth.main(), 1)
            self.assertEqual(WebAuthDatabase(db_path).list_users(), [])


class SeedDemoUsersTests(unittest.TestCase):
    """Test viec tao 3 tai khoan mẫu bang ONCOVISION_SEED_DEMO_USERS=1."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "onco.db"

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir.name, ignore_errors=True)

    def _env(self, **kwargs: str) -> dict[str, str]:
        env = dict(os.environ)
        env.update(kwargs)
        return env

    def test_hash_password_accepts_10_char_for_seed(self) -> None:
        """Mat khau 10 ky tu duoc chap nhan khi min_length=10 (chi cho 3 tk mau)."""
        h = hash_password("OncoVision", min_length=10)
        self.assertTrue(verify_password("OncoVision", h))
        with self.assertRaises(ValueError):
            hash_password("OncoVision")  # mac dinh can 12 ky tu

    def _password_hash_for(self, username: str) -> str | None:
        import sqlite3

        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT password_hash FROM web_users WHERE username = ?", (username,)
            ).fetchone()
        return row[0] if row else None

    def test_ensure_default_admin_creates_three_accounts(self) -> None:
        """ONCOVISION_SEED_DEMO_USERS=1 tao 3 tk: admin, clinician, viewer."""
        from app.web_auth import WebAuthDatabase

        with patch.dict(os.environ, {"ONCOVISION_SEED_DEMO_USERS": "1", "ONCOVISION_ENV": "development"}, clear=False):
            auth_db = WebAuthDatabase(self.db_path)
            created = auth_db.ensure_default_admin()
            self.assertIsNotNone(created)

            users = {u.username: u for u in auth_db.list_users()}
            self.assertEqual(set(users), {"admin", "clinician", "viewer"})
            self.assertEqual(users["admin"].role, "admin")
            self.assertEqual(users["clinician"].role, "clinician")
            self.assertEqual(users["viewer"].role, "viewer")
            for u in users.values():
                self.assertFalse(u.must_change_credentials)
                pw_hash = self._password_hash_for(u.username)
                self.assertIsNotNone(pw_hash)
                self.assertTrue(verify_password("OncoVision@2026", pw_hash))

    def test_ensure_default_admin_does_not_overwrite_existing(self) -> None:
        """Khong tao neu da co user ton tai."""
        from app.web_auth import WebAuthDatabase

        auth_db = WebAuthDatabase(self.db_path)
        auth_db.create_user(
            "existing", hash_password("ExistingPass123!"), "viewer",
            hash_recovery_code("EXIST1"), "e@x.com",
        )

        with patch.dict(os.environ, {"ONCOVISION_SEED_DEMO_USERS": "1"}, clear=False):
            created = auth_db.ensure_default_admin()
            self.assertIsNone(created)
            users = [u.username for u in auth_db.list_users()]
            self.assertEqual(users, ["existing"])

    def test_ensure_default_admin_skips_without_seed(self) -> None:
        """Khong co ONCOVISION_SEED_DEMO_USERS=1 thi khong tao."""
        from app.web_auth import WebAuthDatabase

        with patch.dict(os.environ, {}, clear=True):
            auth_db = WebAuthDatabase(self.db_path)
            created = auth_db.ensure_default_admin()
            self.assertIsNone(created)
            self.assertEqual(auth_db.list_users(), [])

    def test_ensure_default_admin_skips_in_production(self) -> None:
        """ONCOVISION_ENV=production khong duoc tao tai khoan mau."""
        from app.web_auth import WebAuthDatabase

        with patch.dict(
            os.environ,
            {"ONCOVISION_SEED_DEMO_USERS": "1", "ONCOVISION_ENV": "production"},
            clear=False,
        ):
            auth_db = WebAuthDatabase(self.db_path)
            created = auth_db.ensure_default_admin()
            self.assertIsNone(created)
            self.assertEqual(auth_db.list_users(), [])


if __name__ == "__main__":
    unittest.main()
