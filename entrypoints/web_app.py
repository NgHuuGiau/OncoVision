from __future__ import annotations

"""OncoVision Web App — slim entry point that registers blueprint routes.

All route handlers have been moved to entrypoints/web/ for maintainability.
This file only sets up the FastAPI app, middleware, and exception handlers.
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Add project root to sys.path when running from entrypoints/
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from utils.env_loader import load_dotenv_file

load_dotenv_file()

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.sessions import SessionMiddleware

from entrypoints.web.shared import (
    COOKIE_SECURE,
    IS_PRODUCTION,
    OUTPUT_DIR,
    SESSION_SECRET,
    get_auth_db,
    get_medical_service,
    logger,
    require_authenticated,
)
from utils.terminal_encoding import ensure_utf8_console

ensure_utf8_console()

# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_: FastAPI):
    from utils.logger import setup_production_logging
    setup_production_logging()
    logger.info("OncoVision Web Chat khoi dong...")
    get_auth_db().ensure_default_admin()
    try:
        get_medical_service()
        # Model được chọn theo target/modality ở từng ca; không có "model mặc định"
        # để kiểm tra sẵn sàng toàn cục lúc khởi động. Trạng thái chi tiết ở /api/status.
        logger.info("Medical service khoi tao; model duoc chon theo target/modality khi phan tich.")
    except Exception as exc:
        logger.warning("Khong khoi tao duoc medical service: %s", exc)
    yield


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="OncoVision Web Chat",
    description="AI y khoa chuyên về phân tích ảnh y tế — sàng lọc ung thư từ 11 nhóm.",
    version="2.0.0",
    lifespan=lifespan,
    dependencies=[Depends(require_authenticated)],
    docs_url="/docs" if not IS_PRODUCTION else None,
    redoc_url="/redoc" if not IS_PRODUCTION else None,
    openapi_url="/openapi.json" if not IS_PRODUCTION else None,
)

app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    session_cookie="oncovision_session",
    max_age=8 * 60 * 60,
    same_site="lax",
    https_only=COOKIE_SECURE,
)


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

from entrypoints.web.shared import MAX_FORM_BYTES, MAX_UPLOAD_BYTES


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    raw_length = request.headers.get("content-length")
    if not raw_length and request.headers.get("transfer-encoding"):
        return JSONResponse({"detail": "Yêu cầu truyền theo luồng không được hỗ trợ."}, status_code=411)
    if raw_length:
        try:
            request_length = int(raw_length)
        except ValueError:
            return JSONResponse({"detail": "Content-Length không hợp lệ."}, status_code=400)
        max_length = MAX_UPLOAD_BYTES + MAX_FORM_BYTES if request.url.path == "/api/upload" else MAX_FORM_BYTES
        if request_length > max_length:
            return JSONResponse({"detail": "Yêu cầu vượt quá dung lượng cho phép."}, status_code=413)
    return await call_next(request)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("Content-Security-Policy", "default-src 'self'; base-uri 'self'; object-src 'none'; frame-ancestors 'none'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; connect-src 'self' https://cdn.jsdelivr.net blob:; worker-src 'self' blob:")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    if request.url.path.startswith(("/api/", "/output/")):
        response.headers.setdefault("Cache-Control", "no-store")
    if IS_PRODUCTION:
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


# ---------------------------------------------------------------------------
# Register blueprint routes
# ---------------------------------------------------------------------------

from entrypoints.web.anatomy_routes import register_anatomy_routes
from entrypoints.web.cases import register_cases_routes
from entrypoints.web.conversations import register_conversations_routes
from entrypoints.web.health import register_health_routes
from entrypoints.web.pages import register_pages_routes
from entrypoints.web.settings import register_settings_routes
from entrypoints.web.upload_analyze import register_upload_analyze_routes
from entrypoints.web.utils_routes import register_utils_routes

register_pages_routes(app)
register_health_routes(app)
register_upload_analyze_routes(app)
register_cases_routes(app)
register_conversations_routes(app)
register_settings_routes(app)
register_utils_routes(app)
register_anatomy_routes(app)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------

from fastapi.templating import Jinja2Templates

from entrypoints.web.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ConfigurationError,
    InferenceError,
    ModelNotReadyError,
    NotFoundError,
    OncoVisionError,
    PayloadTooLargeError,
    RateLimitError,
    ValidationError,
)
from entrypoints.web.shared import TEMPLATES_DIR

if __name__ == "__main__":
    raise SystemExit(
        "Do not start the Web server directly on the host. Use Docker Compose: "
        "docker compose --env-file .env -f deploy/docker-compose.yml up --build -d"
    )

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _create_onco_exception_handler(status_code: int):
    async def handler(request: Request, exc: OncoVisionError):
        if "text/html" in request.headers.get("accept", "") and not request.url.path.startswith("/api/"):
            return templates.TemplateResponse(
                request, "500.html" if status_code >= 500 else "400.html",
                {"request": request, "detail": exc.message},
                status_code=status_code
            )
        return JSONResponse(
            status_code=status_code,
            content={"ok": False, "detail": exc.message},
        )
    return handler


@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError):
    return await _create_onco_exception_handler(400)(request, exc)


@app.exception_handler(AuthenticationError)
async def auth_exception_handler(request: Request, exc: AuthenticationError):
    return await _create_onco_exception_handler(401)(request, exc)


@app.exception_handler(AuthorizationError)
async def authz_exception_handler(request: Request, exc: AuthorizationError):
    return await _create_onco_exception_handler(403)(request, exc)


@app.exception_handler(NotFoundError)
async def notfound_exception_handler(request: Request, exc: NotFoundError):
    return await _create_onco_exception_handler(404)(request, exc)


@app.exception_handler(ModelNotReadyError)
async def model_not_ready_exception_handler(request: Request, exc: ModelNotReadyError):
    return await _create_onco_exception_handler(503)(request, exc)


@app.exception_handler(ConfigurationError)
async def config_exception_handler(request: Request, exc: ConfigurationError):
    return await _create_onco_exception_handler(500)(request, exc)


@app.exception_handler(InferenceError)
async def inference_exception_handler(request: Request, exc: InferenceError):
    return await _create_onco_exception_handler(500)(request, exc)


@app.exception_handler(RateLimitError)
async def ratelimit_exception_handler(request: Request, exc: RateLimitError):
    return await _create_onco_exception_handler(429)(request, exc)


@app.exception_handler(PayloadTooLargeError)
async def payload_too_large_exception_handler(request: Request, exc: PayloadTooLargeError):
    return await _create_onco_exception_handler(413)(request, exc)


@app.exception_handler(StarletteHTTPException)
async def custom_http_exception_handler(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        if "text/html" in request.headers.get("accept", "") and not request.url.path.startswith("/api/"):
            return templates.TemplateResponse(request, "404.html", {"request": request}, status_code=404)
        return JSONResponse(status_code=404, content={"ok": False, "detail": exc.detail or "Not Found"})
    return JSONResponse(
        status_code=exc.status_code,
        content={"ok": False, "detail": exc.detail},
        headers=exc.headers,
    )


@app.exception_handler(Exception)
async def custom_500_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled server error: %s", exc)
    if "text/html" in request.headers.get("accept", "") and not request.url.path.startswith("/api/"):
        return templates.TemplateResponse(request, "500.html", {"request": request}, status_code=500)
    return JSONResponse(status_code=500, content={"ok": False, "detail": "Internal Server Error"})




