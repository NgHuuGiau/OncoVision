"""Nạp file .env cho các entrypoint chạy local.

Docker Compose tự đọc .env, còn Python thì không. Loader này chỉ điền các biến
CHƯA có trong môi trường (biến thật luôn thắng), bỏ qua comment/dòng trống.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def load_dotenv_file(path: str | Path | None = None) -> dict[str, str]:
    # Không để .env của máy dev ảnh hưởng test: pytest đã import trước khi entrypoint được nạp.
    if path is None and "pytest" in sys.modules:
        return {}
    env_path = Path(path) if path is not None else Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return {}
    loaded: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key or key in os.environ:
            continue
        os.environ[key] = value
        loaded[key] = value
    return loaded
