"""工具函数：图像转换、文件操作。"""
import contextlib
import json
import os
import sys
import time
import uuid
from datetime import datetime
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PySide6.QtGui import QImage, QPixmap


def _normalize_dtype_uint8(img: np.ndarray) -> np.ndarray:
    """Normalize image array bit depth to uint8 [0, 255] without crushing high-bit gradients."""
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return np.rint(img.astype(np.float32) / 257.0).clip(0.0, 255.0).astype(np.uint8)
    if img.dtype == np.uint32:
        return np.rint(img.astype(np.float64) / 16843009.0).clip(0.0, 255.0).astype(np.uint8)
    if img.dtype == np.bool_:
        return img.astype(np.uint8) * 255
    if np.issubdtype(img.dtype, np.floating):
        arr = img.astype(np.float32, copy=False)
        if arr.size == 0:
            return np.zeros(arr.shape, dtype=np.uint8)
        finite_mask = np.isfinite(arr)
        if not np.any(finite_mask):
            return np.zeros(arr.shape, dtype=np.uint8)
        finite_vals = arr[finite_mask]
        min_finite = float(np.min(finite_vals))
        max_finite = float(np.max(finite_vals))
        scale_01 = min_finite >= -1e-6 and max_finite <= 1.0 + 1e-6
        posinf_fill = 1.0 if scale_01 else 255.0
        arr = np.nan_to_num(arr, nan=0.0, posinf=posinf_fill, neginf=0.0)
        if scale_01:
            arr = arr * 255.0
        return np.rint(arr).clip(0.0, 255.0).astype(np.uint8)
    if img.dtype == np.int16 and img.size > 0 and int(np.max(img)) > 255:
        return (
            np.rint(np.clip(img.astype(np.float32), 0.0, 32767.0) / (32767.0 / 255.0))
            .clip(0.0, 255.0)
            .astype(np.uint8)
        )
    return np.clip(img, 0, 255).astype(np.uint8)


def normalize_to_uint8_bgr(img: np.ndarray) -> np.ndarray:
    """Normalize arbitrary image array to 3-channel uint8 BGR."""
    arr = _normalize_dtype_uint8(np.asarray(img))
    if arr.size == 0:
        if arr.ndim >= 2:
            return np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
        return np.zeros((0, 0, 3), dtype=np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3:
        ch = arr.shape[2]
        if ch == 3:
            return arr
        if ch == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        if ch == 1:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if ch == 2:
            return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        return arr[:, :, :3]
    raise ValueError(f"Unsupported image shape: {arr.shape}")


def numpy_to_qpixmap(img_bgr: np.ndarray) -> QPixmap:
    """BGR numpy array → QPixmap。"""
    if img_bgr is None:
        return QPixmap()
    arr = np.asarray(img_bgr)
    if arr.size == 0:
        return QPixmap()
    img = normalize_to_uint8_bgr(arr)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    rgb_contiguous = np.ascontiguousarray(rgb)
    qimg = QImage(rgb_contiguous.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    # Must copy because rgb_contiguous data may be garbage collected
    return QPixmap.fromImage(qimg.copy())


def qpixmap_to_numpy(pixmap: QPixmap) -> Optional[np.ndarray]:
    """QPixmap → BGR numpy array。"""
    if pixmap is None or pixmap.isNull():
        return None
    qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
    w, h = qimg.width(), qimg.height()
    ptr = qimg.bits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 3))
    return cv2.cvtColor(arr.copy(), cv2.COLOR_RGB2BGR)


@contextlib.contextmanager
def suppress_stderr():
    """Temporarily redirect stderr to devnull."""
    if sys.stderr is None:
        yield
        return
    try:
        fd = sys.stderr.fileno()
    except Exception:
        yield
        return
    saved_fd = os.dup(fd)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), fd)
            yield
    finally:
        os.dup2(saved_fd, fd)
        os.close(saved_fd)


def ensure_dir(path: str) -> str:
    """Create directory if it does not exist and return the path."""
    os.makedirs(path, exist_ok=True)
    return path


def write_json_file(path: str, payload: Dict[str, Any]) -> None:
    """Write a dictionary as a JSON file, creating parent directories as needed."""
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def timestamp_str() -> str:
    """Return a timestamp string suitable for filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_basename(path: Optional[str], fallback: str = "image") -> str:
    """Return the stem of a file path, or *fallback* if path is empty."""
    if not path:
        return fallback
    return os.path.splitext(os.path.basename(path))[0]


_SUPPORTED_SAVE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"})


def _replace_file(src: str, dst: str, attempts: int = 5) -> None:
    """os.replace that waits for virus scanners or viewers briefly holding the file."""
    for attempt in range(1, attempts + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(0.1)


def save_image(path: str, bgr_img: np.ndarray) -> str:
    """Encode and save a BGR image to disk.

    The data goes to a temporary file first, so a failed write neither leaves a
    partial image behind nor damages an existing file.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in _SUPPORTED_SAVE_EXTS:
        ext = ".png"
        path = path + ext
    with suppress_stderr():
        if ext in (".tiff", ".tif"):
            params = []
        elif ext == ".webp":
            params = [cv2.IMWRITE_WEBP_QUALITY, 95]
        elif ext in (".jpg", ".jpeg"):
            params = [cv2.IMWRITE_JPEG_QUALITY, 95]
        else:
            params = []
        success, buf = cv2.imencode(ext, bgr_img, params)
    if not success:
        raise RuntimeError("Failed to encode image")
    tmp_path = os.path.join(os.path.dirname(path), f"~{uuid.uuid4().hex[:7]}")
    # "x" refuses an existing file, so the clean-up below can only remove our own.
    handle = open(tmp_path, "xb")
    try:
        with handle:
            handle.write(buf)
        _replace_file(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise
    return path


def read_image(path: str) -> Optional[np.ndarray]:
    """Read an image from disk, handling Unicode paths and normalizing to uint8 BGR."""
    if not path or not os.path.isfile(path):
        return None
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        if buf.size == 0:
            return None
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            return None
        return normalize_to_uint8_bgr(img)
    except Exception:
        return None
