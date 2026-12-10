"""Custom exceptions for web API with structured error handling."""
from __future__ import annotations

from fastapi import HTTPException


class OncoVisionError(Exception):
    """Base exception for OncoVision web API."""
    
    def __init__(self, message: str, status_code: int = 500, error_code: str | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code or self.__class__.__name__


class ValidationError(OncoVisionError):
    """Input validation failed."""
    
    def __init__(self, message: str, field: str | None = None):
        super().__init__(message, status_code=400, error_code="VALIDATION_ERROR")
        self.field = field


class AuthenticationError(OncoVisionError):
    """Authentication failed."""
    
    def __init__(self, message: str = "Xác thực thất bại."):
        super().__init__(message, status_code=401, error_code="AUTHENTICATION_ERROR")


class AuthorizationError(OncoVisionError):
    """Authorization failed."""
    
    def __init__(self, message: str = "Không có quyền truy cập."):
        super().__init__(message, status_code=403, error_code="AUTHORIZATION_ERROR")


class NotFoundError(OncoVisionError):
    """Resource not found."""
    
    def __init__(self, message: str = "Không tìm thấy tài nguyên."):
        super().__init__(message, status_code=404, error_code="NOT_FOUND")


class ModelNotReadyError(OncoVisionError):
    """Model not available or not ready."""
    
    def __init__(self, message: str, model_name: str | None = None):
        super().__init__(message, status_code=503, error_code="MODEL_NOT_READY")
        self.model_name = model_name


class ConfigurationError(OncoVisionError):
    """System configuration error."""
    
    def __init__(self, message: str = "Cấu hình hệ thống không hợp lệ."):
        super().__init__(message, status_code=500, error_code="CONFIGURATION_ERROR")


class InferenceError(OncoVisionError):
    """Inference failed."""
    
    def __init__(self, message: str = "Phân tích thất bại.", cause: Exception | None = None):
        super().__init__(message, status_code=500, error_code="INFERENCE_ERROR")
        self.cause = cause


class RateLimitError(OncoVisionError):
    """Rate limit exceeded."""
    
    def __init__(self, message: str = "Quá nhiều yêu cầu. Vui lòng thử lại sau."):
        super().__init__(message, status_code=429, error_code="RATE_LIMIT")


class PayloadTooLargeError(OncoVisionError):
    """Upload payload too large."""
    
    def __init__(self, message: str = "File quá lớn."):
        super().__init__(message, status_code=413, error_code="PAYLOAD_TOO_LARGE")


def map_exception_to_http(exc: Exception) -> HTTPException:
    """Map OncoVision exceptions to FastAPI HTTPException with consistent format."""
    
    if isinstance(exc, OncoVisionError):
        return HTTPException(
            status_code=exc.status_code,
            detail=exc.message
        )
    
    # Default mapping for standard exceptions
    if isinstance(exc, ValueError):
        return HTTPException(
            status_code=400,
            detail=str(exc)
        )
    if isinstance(exc, FileNotFoundError):
        return HTTPException(
            status_code=503,
            detail=str(exc)
        )
    if isinstance(exc, PermissionError):
        return HTTPException(
            status_code=403,
            detail="Truy cập bị từ chối."
        )
    if isinstance(exc, TimeoutError):
        return HTTPException(
            status_code=504,
            detail="Yêu cầu hết thời gian chờ."
        )
    
    # Generic fallback
    return HTTPException(
        status_code=500,
        detail="Lỗi máy chủ nội bộ. Vui lòng thử lại sau."
    )
