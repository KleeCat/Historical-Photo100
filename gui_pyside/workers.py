"""后台工作线程：模型加载、图像处理、批处理。

使用 QThread + Signal/Slot 替代 threading.Thread + queue.Queue。
"""
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from . import processing as _processing
from .metrics import calculate_metrics
from .models import ModelManager
from .processing import (
    UserCancelledError, auto_tile_size, blend_images, blend_with_lr,
    apply_unsharp_mask, apply_film_grain, suppress_edge_ringing,
    apply_scratch_repair, SCRATCH_MASK_THRESHOLD, SCRATCH_INPAINT_RADIUS,
    clamp_value, estimate_image_metrics,
    TEXTURE_ENABLED, TEXTURE_MODEL_ID, IMAGE_EXTS,
)
from .utils import (
    ensure_dir, save_image, safe_basename, timestamp_str, write_json_file, read_image,
)

logger = logging.getLogger(__name__)

_ORIG_APPLY_SCRATCH_REPAIR = apply_scratch_repair
_ORIG_SCRATCH_MASK_THRESHOLD = SCRATCH_MASK_THRESHOLD
_ORIG_SCRATCH_INPAINT_RADIUS = SCRATCH_INPAINT_RADIUS
_ORIG_TEXTURE_ENABLED = TEXTURE_ENABLED
_ORIG_TEXTURE_MODEL_ID = TEXTURE_MODEL_ID


def _is_int_scale(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def loaded_esrgan_scale(model_manager: ModelManager) -> Optional[int]:
    """返回当前已加载 ESRGAN 模型的倍率；未加载或无法判断时返回 None。"""
    upsampler = getattr(model_manager, "upsampler", None)
    if upsampler is None:
        return None
    loaded_scale = getattr(upsampler, "scale", None)
    if not _is_int_scale(loaded_scale):
        model = getattr(model_manager, "model", None)
        loaded_scale = getattr(model, "scale", None)
    if not _is_int_scale(loaded_scale):
        loaded_scale = getattr(model_manager, "esrgan_scale", None)
    if not _is_int_scale(loaded_scale):
        loaded_scale = getattr(model_manager, "scale", None)
    return loaded_scale if _is_int_scale(loaded_scale) else None


def _ensure_esrgan_scale(model_manager: ModelManager, scale: int) -> None:
    """确保当前已加载的 ESRGAN 模型与目标倍率一致。"""
    if getattr(model_manager, "upsampler", None) is None:
        model_manager.load_esrgan(scale)
        return
    loaded_scale = loaded_esrgan_scale(model_manager)
    if loaded_scale is not None and loaded_scale != scale:
        model_manager.load_esrgan(scale)


def allocate_batch_output_paths(
    file_list: List[str], output_dir: str, scale: int
) -> List[str]:
    """为批处理输入文件分配互不冲突的输出路径（Windows 大小写不敏感，且不覆盖已有文件）。"""
    stems_folded = [
        (os.path.splitext(os.path.basename(p))[0] or "image").casefold()
        for p in file_list
    ]
    stem_counts: Dict[str, int] = {}
    for folded in stems_folded:
        stem_counts[folded] = stem_counts.get(folded, 0) + 1

    claimed: set[str] = set()
    allocated: List[str] = []

    for filepath, folded in zip(file_list, stems_folded):
        basename = os.path.basename(filepath)
        stem, ext = os.path.splitext(basename)
        if not stem:
            stem = "image"
        if stem_counts.get(folded, 0) > 1:
            ext_tag = ext.lstrip(".").lower()
            base_stem = f"{stem}_{ext_tag}" if ext_tag else stem
        else:
            base_stem = stem

        prefix = f"{base_stem}_x{scale}"
        candidate = os.path.join(output_dir, f"{prefix}.png")
        suffix_idx = 1
        while (
            os.path.abspath(candidate).casefold() in claimed
            or os.path.exists(candidate)
        ):
            candidate = os.path.join(output_dir, f"{prefix}_{suffix_idx}.png")
            suffix_idx += 1

        claimed.add(os.path.abspath(candidate).casefold())
        allocated.append(candidate)

    return allocated


def _ensure_non_overwriting_path(path: str, claimed: set[str]) -> str:
    """保存前再次确认目标文件不存在，避免运行期间新增同名文件被覆盖。"""
    if not os.path.exists(path):
        claimed.add(os.path.abspath(path).casefold())
        return path
    root, ext = os.path.splitext(path)
    if not ext:
        ext = ".png"
    suffix_idx = 1
    while True:
        candidate = f"{root}_{suffix_idx}{ext}"
        norm = os.path.abspath(candidate).casefold()
        if norm not in claimed and not os.path.exists(candidate):
            claimed.add(norm)
            return candidate
        suffix_idx += 1


def _run_restoration_pipeline(
    model_manager: ModelManager,
    img_input: np.ndarray,
    settings: Dict[str, Any],
    cancel_check: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[float, str], None]] = None,
    on_stage: Optional[Callable[[str], None]] = None,
    timing: Optional[Dict[str, float]] = None,
    report: Optional[Dict[str, Any]] = None,
    capture_features: bool = False,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """单张与批处理共享的完整修复流水线。

    ``report`` 收集实际执行情况：``warnings`` 列出被跳过的步骤（"简述: 原因"），
    ``scratch_repair_applied`` / ``face_enhance_applied`` 记录是否真正生效（未检测到人脸时为 False），
    ``tile_size`` 为实际使用的分块大小（0 表示整图）。

    Returns:
        (restored_output, preprocessed_input, used_face_enhance)
    """
    def _check_cancel() -> None:
        if cancel_check is not None and cancel_check():
            raise UserCancelledError("Cancelled")

    report = {} if report is None else report
    skipped: List[str] = report.setdefault("warnings", [])
    report["scratch_repair_applied"] = False
    report["face_enhance_applied"] = False

    scale = int(settings.get("scale", 4))
    face_enhance = bool(settings.get("face_enhance", False))
    face_blend = float(np.clip(settings.get("face_blend", 0.65), 0.4, 0.9))
    natural_blend = float(np.clip(settings.get("natural_blend", 0.0), 0.0, 0.12))
    texture_boost = float(np.clip(settings.get("texture_boost", 0.08), 0.0, 0.35))
    film_grain = float(settings.get("film_grain", 0.0))
    scratch_repair = bool(settings.get("scratch_repair", False))

    _check_cancel()
    _ensure_esrgan_scale(model_manager, scale)

    working_img = img_input

    # 1. Scratch repair
    if scratch_repair:
        _check_cancel()
        if on_progress is not None:
            on_progress(0.05, "Repairing scratches...")
        if on_stage is not None:
            on_stage("scratch")
        stage_start = time.perf_counter()
        model_manager.load_scratch_model_if_needed()
        _check_cancel()
        scratch_fn = (
            apply_scratch_repair
            if apply_scratch_repair is not _ORIG_APPLY_SCRATCH_REPAIR
            else _processing.apply_scratch_repair
        )
        mask_threshold = (
            SCRATCH_MASK_THRESHOLD
            if SCRATCH_MASK_THRESHOLD != _ORIG_SCRATCH_MASK_THRESHOLD
            else _processing.SCRATCH_MASK_THRESHOLD
        )
        inpaint_radius = (
            SCRATCH_INPAINT_RADIUS
            if SCRATCH_INPAINT_RADIUS != _ORIG_SCRATCH_INPAINT_RADIUS
            else _processing.SCRATCH_INPAINT_RADIUS
        )
        before_scratch = working_img
        working_img = scratch_fn(
            before_scratch,
            model_manager.scratch_model,
            model_manager.device,
            mask_threshold,
            inpaint_radius,
        )
        if model_manager.scratch_model is None:
            skipped.append(
                "Scratch repair skipped: no usable scratch model (check SCRATCH_MODEL_PATH)"
            )
        else:
            # An empty mask returns the input unchanged, without inpainting.
            report["scratch_repair_applied"] = working_img is not before_scratch
        if timing is not None:
            timing["scratch"] = round(time.perf_counter() - stage_start, 3)

    # 2. Upscale
    _check_cancel()
    if on_progress is not None:
        on_progress(0.10, f"Upscaling image (x{scale})...")
    if on_stage is not None:
        on_stage("upscale")
    stage_start = time.perf_counter()
    h_in, w_in = working_img.shape[:2]
    tile = auto_tile_size(h_in, w_in, scale)

    def _on_tile(done: int, count: int) -> None:
        if on_progress is not None:
            on_progress(
                0.10 + 0.55 * done / count,
                f"Upscaling image (x{scale})... tile {done}/{count}",
            )

    sr_base, _ = model_manager.enhance(
        working_img, scale, tile,
        cancel_check=cancel_check, on_tile=_on_tile, capture_features=capture_features,
    )
    report["tile_size"] = getattr(model_manager, "last_tile_size", tile)
    if timing is not None:
        timing["upscale"] = round(time.perf_counter() - stage_start, 3)
    output = sr_base

    _check_cancel()
    if on_progress is not None:
        on_progress(0.65, "Upscale complete. Refining details...")
    if on_stage is not None:
        on_stage("refine")

    # 3. Face enhancement
    used_face_enhance = False
    if face_enhance:
        _check_cancel()
        if on_progress is not None:
            on_progress(0.70, "Applying face enhancement...")
        if on_stage is not None:
            on_stage("face")
        stage_start = time.perf_counter()
        try:
            if (
                model_manager.face_enhancer is None
                or model_manager.face_enhancer_scale != scale
            ):
                model_manager.load_face_enhancer(scale)
            _check_cancel()
            face_output, faces_found = model_manager.enhance_faces(working_img, sr_base)
            if face_output is None:
                skipped.append("Face enhancement skipped: no result returned")
            elif faces_found:
                output = blend_images(face_output, sr_base, face_blend)
                used_face_enhance = True
                report["face_enhance_applied"] = True
        except UserCancelledError:
            raise
        except Exception as e:
            logger.warning("Face enhance failed: %s", e)
            skipped.append(f"Face enhancement skipped: {e}")
        if timing is not None:
            timing["face"] = round(time.perf_counter() - stage_start, 3)

    # 4. Blend + edge ringing + unsharp mask
    _check_cancel()
    if on_progress is not None:
        on_progress(0.80, "Blending fine details...")
    if on_stage is not None:
        on_stage("blend")
    stage_start = time.perf_counter()
    if natural_blend <= 0.0 and texture_boost <= 0.0:
        output = suppress_edge_ringing(output, working_img, strength=0.25)
    else:
        dehalo_strength = 0.62 if natural_blend <= 0.02 else 0.50
        output = suppress_edge_ringing(output, working_img, strength=dehalo_strength)
        output = blend_with_lr(output, working_img, natural_blend)
        output = apply_unsharp_mask(output, texture_boost, blend_weight=natural_blend)
    if timing is not None:
        timing["blend"] = round(time.perf_counter() - stage_start, 3)

    # 5. Texture generation
    tex_enabled = (
        TEXTURE_ENABLED
        if TEXTURE_ENABLED != _ORIG_TEXTURE_ENABLED
        else _processing.TEXTURE_ENABLED
    )
    tex_model_id = (
        TEXTURE_MODEL_ID
        if TEXTURE_MODEL_ID != _ORIG_TEXTURE_MODEL_ID
        else _processing.TEXTURE_MODEL_ID
    )
    if tex_enabled and tex_model_id:
        try:
            _check_cancel()
            if on_progress is not None:
                on_progress(0.88, "Generating texture details...")
            if on_stage is not None:
                on_stage("texture")
            stage_start = time.perf_counter()
            output = model_manager.apply_texture_generation(
                output, cancel_check=cancel_check
            )
            if timing is not None:
                timing["texture"] = round(time.perf_counter() - stage_start, 3)
        except UserCancelledError:
            raise
        except Exception as e:
            logger.warning("Texture generation skipped: %s", e)
            skipped.append(f"Texture generation skipped: {e}")

    # 6. Film grain (with grain_cap logic)
    _check_cancel()
    grain_cap = 0.02 if (natural_blend <= 0.0 and texture_boost <= 0.0) else film_grain
    effective_grain = (
        min(film_grain, grain_cap)
        if (natural_blend <= 0.0 and texture_boost <= 0.0)
        else film_grain
    )
    output = apply_film_grain(output, effective_grain)
    _check_cancel()

    return output, working_img, used_face_enhance


class ModelLoadWorker(QThread):
    """后台加载模型。"""
    progress = Signal(float, str)
    finished = Signal(bool, str)

    def __init__(self, model_manager: ModelManager, scale: int) -> None:
        super().__init__()
        self.model_manager = model_manager
        self.scale = scale

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                self.finished.emit(False, "Cancelled")
                return
            self.progress.emit(0.3, "Loading model...")
            self.model_manager.load_esrgan(self.scale)
            if self.isInterruptionRequested():
                self.finished.emit(False, "Cancelled")
                return
            self.progress.emit(1.0, f"Model x{self.scale} loaded")
            self.finished.emit(True, f"Model x{self.scale} loaded | Device: {self.model_manager.device}")
        except Exception as e:
            logger.error("Model load failed: %s", e)
            self.finished.emit(False, str(e))


class ProcessWorker(QThread):
    """后台单张图像处理。"""
    progress = Signal(float, str)
    stage_changed = Signal(str)
    image_ready = Signal(object)
    metrics_ready = Signal(dict)
    finished = Signal(bool, str)

    def __init__(
        self,
        model_manager: ModelManager,
        img_input: np.ndarray,
        input_path: Optional[str],
        gt_img: Optional[np.ndarray],
        settings: Dict[str, Any],
        output_base_dir: Optional[str] = None,
        input_revision: Optional[int] = None,
        gt_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.model_manager = model_manager
        self.img_input = img_input.copy()
        self.input_path = input_path
        self.gt_img = gt_img.copy() if gt_img is not None else None
        self.gt_path = gt_path
        self.settings = dict(settings)
        self.output_base_dir = output_base_dir
        self.input_revision = input_revision
        self.output_path: Optional[str] = None
        self.run_dir: Optional[str] = None
        self.run_meta: Dict[str, Any] = {}
        self.elapsed: Optional[float] = None

    def _is_cancelled(self) -> bool:
        return self.isInterruptionRequested()

    def _check_cancel(self) -> None:
        if self._is_cancelled():
            raise UserCancelledError("Cancelled")

    def run(self) -> None:
        start_time = time.perf_counter()
        scale = int(self.settings.get("scale", 4))
        face_enhance = bool(self.settings.get("face_enhance", False))
        natural_blend = float(np.clip(self.settings.get("natural_blend", 0.0), 0.0, 0.12))
        texture_boost = float(np.clip(self.settings.get("texture_boost", 0.08), 0.0, 0.35))
        film_grain = float(self.settings.get("film_grain", 0.0))
        scratch_repair = bool(self.settings.get("scratch_repair", False))

        base_name = safe_basename(self.input_path)
        run_id = timestamp_str()
        run_root = self.output_base_dir or os.path.join(
            os.path.dirname(os.path.abspath(self.input_path or ".")),
            "outputs",
        )
        # Windows drops trailing spaces and dots from folder names.
        self.run_dir = os.path.join(run_root, f"{run_id}_{base_name}".rstrip(" ."))
        self.output_path = os.path.join(self.run_dir, f"{base_name}_x{scale}.png")

        self.run_meta = {
            "run_id": run_id,
            "timestamp": timestamp_str(),
            "input_path": os.path.basename(self.input_path) if self.input_path else None,
            "scale_factor": scale,
            "device": str(self.model_manager.device),
            "face_enhance": face_enhance,
            "scratch_repair": scratch_repair,
            "natural_blend": natural_blend,
            "texture_boost": texture_boost,
            "film_grain": film_grain,
            "timing": {},
        }

        report: Dict[str, Any] = {}
        try:
            ensure_dir(self.run_dir)
            output, input_img, used_face_enhance = _run_restoration_pipeline(
                self.model_manager,
                self.img_input,
                self.settings,
                cancel_check=self._is_cancelled,
                on_progress=self.progress.emit,
                on_stage=self.stage_changed.emit,
                timing=self.run_meta["timing"],
                report=report,
                capture_features=True,
            )

            self._check_cancel()
            self.progress.emit(0.95, "Finalizing...")
            self.stage_changed.emit("finalize")

            # Save output
            save_image(self.output_path, output)
            # Reload from disk for stable buffer
            stable = read_image(self.output_path)
            if stable is not None:
                output = stable

            self.image_ready.emit(output)

            if self.gt_img is not None:
                try:
                    metrics = calculate_metrics(output, self.gt_img)
                    self.metrics_ready.emit(metrics)
                except Exception as e:
                    logger.warning("Metrics calculation in worker failed: %s", e)

            # The result is safe on disk: problems from here on are only warnings.
            warnings: List[str] = report["warnings"]
            input_snap_path = os.path.join(self.run_dir, f"{base_name}_input.png")
            try:
                save_image(input_snap_path, input_img)
            except Exception as e:
                logger.warning("Input snapshot not saved: %s", e)
                warnings.append(f"Input snapshot not saved: {e}")

            self.elapsed = time.perf_counter() - start_time
            self.run_meta["elapsed_sec"] = round(self.elapsed, 3)
            self.run_meta["timing"]["total"] = round(self.elapsed, 3)

            # Write run log
            self.run_meta.update(report)
            try:
                write_json_file(
                    os.path.join(self.run_dir, "run_log.json"), self.run_meta
                )
            except Exception as e:
                logger.warning("Run log not saved: %s", e)
                warnings.append(f"Run log not saved: {e}")

            status = f"Done (x{scale})"
            if face_enhance and not used_face_enhance:
                status = f"Done (x{scale} Standard Mode)"
            if warnings:
                status += " - " + "; ".join(w.split(":", 1)[0] for w in warnings)
            self.progress.emit(1.0, status)
            self.finished.emit(True, status)

        except UserCancelledError:
            self.elapsed = time.perf_counter() - start_time
            self.finished.emit(False, "Cancelled")
        except Exception as e:
            self.elapsed = time.perf_counter() - start_time
            logger.error("Processing failed: %s", e)
            self.finished.emit(False, str(e))


class BatchWorker(QThread):
    """后台批处理。"""
    item_started = Signal(int, int, str)   # (index, total, filename)
    item_done = Signal(int, int)           # (index, total)
    progress = Signal(float, str)
    finished = Signal(bool, str, list)     # (success, message, errors)

    def __init__(
        self,
        model_manager: ModelManager,
        file_list: List[str],
        settings: Dict[str, Any],
        output_dir: str,
        retry_limit: int = 1,
    ) -> None:
        super().__init__()
        self.model_manager = model_manager
        self.file_list = list(file_list)
        self.settings = dict(settings)
        self.output_dir = output_dir
        self.retry_limit = retry_limit
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.output_paths: List[str] = []

    def _is_cancelled(self) -> bool:
        return self.isInterruptionRequested()

    def run(self) -> None:
        try:
            success, message, errors = self._run_batch()
        except Exception as e:
            logger.error("Batch failed: %s", e)
            self.errors = [*self.errors, str(e)]
            success, message, errors = False, "Batch failed", self.errors
        self.finished.emit(success, message, errors)

    def _run_batch(self) -> Tuple[bool, str, List[str]]:
        total = len(self.file_list)
        scale = int(self.settings.get("scale", 4))
        errors: List[str] = []
        ensure_dir(self.output_dir)

        allocated_paths = allocate_batch_output_paths(
            self.file_list, self.output_dir, scale
        )
        claimed_paths: set[str] = {
            os.path.abspath(p).casefold() for p in allocated_paths
        }
        saved_paths: List[str] = []
        items_with_warnings = 0
        cancelled = False

        if total > 0 and not self._is_cancelled():
            try:
                _ensure_esrgan_scale(self.model_manager, scale)
            except Exception as e:
                logger.error("Batch ESRGAN model load failed: %s", e)
                self.errors = [f"Model load x{scale}: {e}"]
                return False, f"Batch done with {len(self.errors)} errors", self.errors

        for idx, (filepath, planned_out_path) in enumerate(
            zip(self.file_list, allocated_paths)
        ):
            if self._is_cancelled():
                cancelled = True
                break

            basename = os.path.basename(filepath)
            self.item_started.emit(idx, total, basename)
            self.progress.emit(idx / total, f"Batch {idx + 1}/{total}: {basename}")

            retries = 0
            success = False
            sr_output: Optional[np.ndarray] = None
            report: Dict[str, Any] = {}
            while retries <= self.retry_limit and not success:
                if self._is_cancelled():
                    cancelled = True
                    break
                try:
                    # A retry after a failed save reuses the finished result.
                    if sr_output is None:
                        img = read_image(filepath)
                        if img is None:
                            raise RuntimeError(f"Failed to read: {basename}")

                        report = {}
                        sr_output, _, _ = _run_restoration_pipeline(
                            self.model_manager,
                            img,
                            self.settings,
                            cancel_check=self._is_cancelled,
                            report=report,
                        )

                    if self._is_cancelled():
                        cancelled = True
                        break

                    out_path = _ensure_non_overwriting_path(
                        planned_out_path, claimed_paths
                    )
                    save_image(out_path, sr_output)
                    saved_paths.append(out_path)
                    success = True

                except UserCancelledError:
                    cancelled = True
                    break
                except Exception as e:
                    if self._is_cancelled():
                        cancelled = True
                        break
                    retries += 1
                    if retries > self.retry_limit:
                        errors.append(f"{basename}: {e}")
                        logger.error("Batch item failed: %s - %s", basename, e)

            if cancelled or self._is_cancelled():
                cancelled = True
                break

            if success and report["warnings"]:
                items_with_warnings += 1
                self.warnings.extend(f"{basename}: {w}" for w in report["warnings"])
            self.item_done.emit(idx, total)

        self.output_paths = saved_paths
        self.errors = errors
        if cancelled or self._is_cancelled():
            return False, "Batch cancelled", errors
        if errors:
            return False, f"Batch done with {len(errors)} errors", errors
        message = f"Batch complete: {total} images"
        if items_with_warnings:
            message += f", {items_with_warnings} with skipped steps"
        return True, message, errors
