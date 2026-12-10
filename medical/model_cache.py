"""Cache for failed model loads to prevent repeated attempts"""
import threading
import time
from pathlib import Path

# Cache of failed model loads: path -> (error_message, timestamp)
_failed_model_cache: dict[str, tuple[str, float]] = {}
_cache_lock = threading.RLock()
CACHE_TTL = 300  # 5 minutes

def get_cached_error(model_path: str) -> str | None:
    """Get cached error for a model path if within TTL"""
    path = str(Path(model_path).resolve())
    with _cache_lock:
        if path in _failed_model_cache:
            error_msg, timestamp = _failed_model_cache[path]
            if time.time() - timestamp < CACHE_TTL:
                return error_msg
            else:
                # Expired, remove from cache
                del _failed_model_cache[path]
    return None

def cache_error(model_path: str, error_msg: str) -> None:
    """Cache an error for a model path"""
    path = str(Path(model_path).resolve())
    with _cache_lock:
        _failed_model_cache[path] = (error_msg, time.time())

def clear_cache() -> None:
    """Clear the failed model cache"""
    with _cache_lock:
        _failed_model_cache.clear()
