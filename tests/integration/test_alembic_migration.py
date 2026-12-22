"""Migration Alembic phải chạy được trên DB mới và DB đã có schema (chưa stamp)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("alembic")

from alembic import command
from alembic.config import Config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _config(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    # env.py đọc ONCOVISION_DB_PATH, không dùng sqlalchemy.url của Config.
    monkeypatch.setenv("ONCOVISION_DB_PATH", db_path.as_posix())
    cfg = Config(str(PROJECT_ROOT / "config" / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "config" / "alembic"))
    return cfg


def _version(db_path: Path) -> str:
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]


def test_upgrade_creates_schema_on_fresh_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "fresh.db"
    command.upgrade(_config(db_path, monkeypatch), "head")
    with closing(sqlite3.connect(db_path)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "medical_cases" in tables
    assert _version(db_path) == "001_initial"


def test_upgrade_skips_existing_schema_without_stamp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("CREATE TABLE medical_cases (id INTEGER PRIMARY KEY, patient_code TEXT NOT NULL)")
    command.upgrade(_config(db_path, monkeypatch), "head")
    assert _version(db_path) == "001_initial"
