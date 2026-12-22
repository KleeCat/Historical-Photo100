"""主窗口：组装 sidebar + display + statusbar，连接所有信号。"""
import json
import logging
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QFileDialog, QMessageBox,
)

from .display import ImageDisplayWidget
from .dialogs import PreviewDialog
from .models import ModelManager
from .metrics import calculate_metrics
from .processing import (
    clamp_value, estimate_image_metrics, make_comparison_images,
    tensor_to_grid_image, save_feature_grids, IMAGE_EXTS,
    UserCancelledError,
)
from .sidebar import SidebarWidget
from .statusbar import StatusBarWidget
from .styles import generate_stylesheet, UI_WINDOW_WIDTH, UI_WINDOW_HEIGHT, c, UI_COLOR_TEXT_PRIMARY, set_dark_mode
from .icon_helper import clear_cache as clear_icon_cache
from .utils import (
    ensure_dir, read_image, save_image, safe_basename, timestamp_str,
    write_json_file,
)
from .workers import (
    ModelLoadWorker, ProcessWorker, BatchWorker, loaded_esrgan_scale,
)

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """PySide6 主窗口。"""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Image Super-Resolution System (ESRGAN)")
        self.resize(UI_WINDOW_WIDTH, UI_WINDOW_HEIGHT)

        # Core state
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_folder = os.environ.get(
            "REALESRGAN_MODEL_DIR",
            os.path.join(os.path.expanduser("~"), ".cache", "realesrgan"),
        )
        self.model_manager = ModelManager(self.device, self.model_folder)
        self.scale_factor = 4
        self.img_input: Optional[np.ndarray] = None
        self.img_output: Optional[np.ndarray] = None
        self.img_gt: Optional[np.ndarray] = None
        self.input_path: Optional[str] = None
        self.gt_path: Optional[str] = None
        self.last_run_dir: Optional[str] = None
        self.default_output_dir: Optional[str] = None
        self.project_dir = os.path.dirname(os.path.abspath(__file__))
        self.config_path = os.path.join(
            os.path.dirname(self.project_dir), "output_config.json"
        )

        # Worker references & close lifecycle tracking
        self._model_worker: Optional[ModelLoadWorker] = None
        self._process_worker: Optional[ProcessWorker] = None
        self._batch_worker: Optional[BatchWorker] = None
        self._active_workers: List[Any] = []
        self._close_pending = False
        self._close_retry_scheduled = False

        # Monotonic input revision & bound restoration task snapshot
        self._input_revision = 0
        self._output_img: Optional[np.ndarray] = None
        self._output_input_img: Optional[np.ndarray] = None
        self._output_input_path: Optional[str] = None
        self._output_scale: Optional[int] = None
        self._output_feature_maps: List[Any] = []

        # Settings cache
        self._face_enhance = False
        self._scratch_repair = False
        self._face_blend = 0.65
        self._natural_blend = 0.0
        self._texture_boost = 0.08
        self._film_grain = 0.0
        self._dark_mode = False

        # Load config (may set _dark_mode)
        self._load_config()
        set_dark_mode(self._dark_mode)

        # Apply stylesheet
        self.setStyleSheet(generate_stylesheet(dark=self._dark_mode))

        # Build UI
        self._build_ui()
        self._connect_signals()

        # Start model loading
        self.statusbar.set_status(f"Initializing core components ({self.device})...")
        self._start_model_loading()

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Sidebar
        self.sidebar = SidebarWidget()
        layout.addWidget(self.sidebar)

        # Right side: display + statusbar
        right = QVBoxLayout()
        right.setContentsMargins(16, 12, 16, 8)
        right.setSpacing(8)

        self.display = ImageDisplayWidget()
        right.addWidget(self.display, stretch=1)

        self.statusbar = StatusBarWidget()
        right.addWidget(self.statusbar)

        layout.addLayout(right, stretch=1)

        # Set output dir text if loaded
        if self.default_output_dir:
            self.sidebar.set_output_dir_text(self.default_output_dir)

        # Restore dark mode toggle state
        if self._dark_mode:
            self.sidebar.set_dark_mode(True)
            self.sidebar.refresh_icons()
            self.display.refresh_icons()
            self.display.update_overlay_color(True)

    def _connect_signals(self) -> None:
        sb = self.sidebar
        sb.open_image_clicked.connect(self.open_image)
        sb.load_gt_clicked.connect(self.load_gt)
        sb.scale_changed.connect(self._on_scale_changed)
        sb.output_dir_clicked.connect(self._set_output_dir)
        sb.face_enhance_toggled.connect(self._on_face_enhance_toggled)
        sb.scratch_repair_toggled.connect(lambda v: setattr(self, '_scratch_repair', v))
        sb.face_blend_changed.connect(lambda v: setattr(self, '_face_blend', v))
        sb.natural_blend_changed.connect(lambda v: setattr(self, '_natural_blend', v))
        sb.texture_boost_changed.connect(lambda v: setattr(self, '_texture_boost', v))
        sb.film_grain_changed.connect(lambda v: setattr(self, '_film_grain', v))
        sb.compare_toggled.connect(self.display.set_compare_mode)
        sb.compare_split_changed.connect(self.display.set_compare_split)
        sb.start_clicked.connect(self.start_processing)
        sb.batch_clicked.connect(self.run_batch)
        sb.cancel_clicked.connect(self._cancel_processing)
        sb.dark_mode_toggled.connect(self._toggle_dark_mode)

        dp = self.display
        dp.comparison_clicked.connect(self.save_comparison)
        dp.features_clicked.connect(self.export_features)
        dp.open_folder_clicked.connect(self.open_output_folder)
        dp.save_clicked.connect(self.save_result)

    # --- Config ---

    def _load_config(self) -> None:
        if not os.path.exists(self.config_path):
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.default_output_dir = data.get("default_output_dir")
            self._dark_mode = data.get("dark_mode", False)
        except Exception as e:
            logger.warning("Failed to load config: %s", e)

    def _save_config(self) -> None:
        try:
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump({
                    "default_output_dir": self.default_output_dir,
                    "dark_mode": self._dark_mode,
                }, f, indent=2)
        except Exception as e:
            logger.warning("Failed to save config: %s", e)

    # --- Worker & task snapshot helpers ---

    def _get_all_workers(self) -> List[Any]:
        seen: set[int] = set()
        workers: List[Any] = []
        for w in (
            self._model_worker,
            self._process_worker,
            self._batch_worker,
            *self._active_workers,
        ):
            if w is not None and id(w) not in seen:
                seen.add(id(w))
                workers.append(w)
        return workers

    def _is_processing_or_batch_running(self) -> bool:
        return bool(
            (self._process_worker and self._process_worker.isRunning())
            or (self._batch_worker and self._batch_worker.isRunning())
        )

    def _resolve_sender(self, explicit_worker: Any, fallback_worker: Any) -> Any:
        if explicit_worker is not None:
            return explicit_worker
        if hasattr(self, "sender"):
            sender = self.sender()
            if sender is not None:
                return sender
        return fallback_worker

    def _register_worker(self, worker: Any) -> None:
        if worker is None:
            return
        if all(id(w) != id(worker) for w in self._active_workers):
            self._active_workers.append(worker)
        self._track_worker_finished(worker)

    def _track_worker_finished(self, worker: Any) -> None:
        # The mark lives on the worker itself: id() values are reused after deletion.
        if not getattr(worker, "_finish_tracked", False):
            worker._finish_tracked = True
            worker.finished.connect(self._on_tracked_worker_finished)

    def _on_tracked_worker_finished(self, *_args: Any) -> None:
        self._active_workers = [
            w for w in self._active_workers if w.isRunning()
        ]
        if self._close_pending:
            self._check_deferred_close()

    def _check_deferred_close(self) -> None:
        if not self._close_pending:
            return
        for w in self._get_all_workers():
            if w.isRunning():
                w.wait(50)
        if any(w.isRunning() for w in self._get_all_workers()):
            if not self._close_retry_scheduled:
                self._close_retry_scheduled = True
                QTimer.singleShot(50, self._retry_deferred_close)
            return
        self._active_workers = []
        self.close()

    def _retry_deferred_close(self) -> None:
        self._close_retry_scheduled = False
        self._check_deferred_close()

    def _set_bound_output(
        self,
        output_img: np.ndarray,
        input_img: Optional[np.ndarray],
        input_path: Optional[str],
        scale: int,
        feature_maps: Optional[List[Any]] = None,
    ) -> None:
        self.img_output = output_img
        self._output_img = output_img
        self._output_input_img = input_img.copy() if input_img is not None else None
        self._output_input_path = input_path
        self._output_scale = int(scale)
        if feature_maps is not None:
            self._output_feature_maps = list(feature_maps)

    def _clear_bound_output(self) -> None:
        self.img_output = None
        self._output_img = None
        self._output_input_img = None
        self._output_input_path = None
        self._output_scale = None
        self._output_feature_maps = []

    def _is_worker_for_current_input(self, worker: Optional[ProcessWorker]) -> bool:
        if worker is None:
            return False
        if (
            worker.input_revision is not None
            and worker.input_revision != self._input_revision
        ):
            return False
        if worker.input_path != self.input_path:
            return False
        return True

    # --- Model loading ---

    def _start_model_loading(self) -> None:
        if self._close_pending:
            return
        worker = ModelLoadWorker(self.model_manager, self.scale_factor)
        self._model_worker = worker
        self._register_worker(worker)
        worker.progress.connect(self._on_model_load_progress)
        worker.finished.connect(self._on_model_loaded)
        self.sidebar.combo_scale.setEnabled(False)
        worker.start()

    def _on_model_load_progress(
        self,
        value: float,
        text: str,
        worker: Optional[ModelLoadWorker] = None,
    ) -> None:
        if self._close_pending:
            return
        active_worker = self._resolve_sender(worker, self._model_worker)
        if (
            active_worker is not None
            and self._model_worker is not None
            and active_worker is not self._model_worker
        ):
            return
        self.statusbar.set_status(text)

    def _on_model_loaded(
        self,
        success: bool,
        msg: str,
        worker: Optional[ModelLoadWorker] = None,
    ) -> None:
        if self._close_pending:
            return
        active_worker = self._resolve_sender(worker, self._model_worker)
        if (
            active_worker is not None
            and self._model_worker is not None
            and active_worker is not self._model_worker
        ):
            return
        if not self._is_processing_or_batch_running():
            self.sidebar.combo_scale.setEnabled(True)
        if success:
            self.statusbar.set_status(msg)
            return
        # The previous model stays loaded, so show the scale that is really in use.
        loaded_scale = loaded_esrgan_scale(self.model_manager)
        if loaded_scale is not None and loaded_scale != self.scale_factor:
            self.scale_factor = loaded_scale
            self.sidebar.set_scale(loaded_scale)
        if msg == "Cancelled":
            self.statusbar.set_status("Model load cancelled")
        else:
            status = "Model load failed"
            if loaded_scale is not None:
                status += f"; still using x{loaded_scale}"
            self.statusbar.set_status(status)
            QMessageBox.critical(self, "Model Error", msg)

    def _on_scale_changed(self, scale: int) -> None:
        if self._close_pending or self._is_processing_or_batch_running():
            return
        self.scale_factor = scale
        self.statusbar.set_status(f"Switching to x{scale} model...")
        self._start_model_loading()

    def _ensure_model_ready(self) -> bool:
        """模型可用时返回 True；否则提示用户，并在从未加载成功时重新加载。"""
        if self._model_worker and self._model_worker.isRunning():
            QMessageBox.warning(self, "Model", "Model is still loading. Please wait.")
            return False
        if self.model_manager.upsampler is None:
            QMessageBox.warning(
                self, "Model",
                f"Model x{self.scale_factor} is not loaded. It will be loaded again now; "
                "please start again once it is ready.",
            )
            self._start_model_loading()
            return False
        return True

    # --- File operations ---

    def open_image(self) -> None:
        if self._close_pending:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.jpg *.png *.jpeg *.bmp)"
        )
        if not path:
            return
        img = read_image(path)
        if img is None:
            QMessageBox.critical(self, "Error", f"Failed to load image: {path}")
            return
        self._input_revision += 1
        self.input_path = path
        self.img_input = img
        self._clear_bound_output()
        self.img_gt = None
        self.gt_path = None

        self.display.show_input(img, os.path.basename(path))
        self.display.clear_output()
        self.display.show_overlay("Waiting for processing...")
        self.display.set_toolbar_enabled()
        self.display.reset_view()

        self.statusbar.set_status(f"Loaded: {os.path.basename(path)}")
        self.statusbar.set_progress(0)

        self.sidebar.update_resolution(
            (img.shape[1], img.shape[0]), None
        )
        self.sidebar.update_metrics("PSNR: --", "SSIM: --", "Load GT for metrics")

        self._auto_tune_parameters()

    def load_gt(self) -> None:
        if self._close_pending:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Ground Truth", "", "Images (*.jpg *.png *.jpeg *.bmp)"
        )
        if not path:
            return
        img = read_image(path)
        if img is None:
            QMessageBox.critical(self, "Error", f"Failed to load GT: {path}")
            return
        self.img_gt = img
        self.gt_path = path
        self.sidebar.lbl_gt_hint.setText(f"GT: {os.path.basename(path)}")
        self._update_metrics()

    def _set_output_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if d:
            self.default_output_dir = d
            self._save_config()
            self.sidebar.set_output_dir_text(d)
            self.statusbar.set_status("Output directory updated.")

    def _on_face_enhance_toggled(self, checked: bool) -> None:
        self._face_enhance = checked

    def _toggle_dark_mode(self, dark: bool) -> None:
        self._dark_mode = dark
        set_dark_mode(dark)
        clear_icon_cache()
        self.setStyleSheet(generate_stylesheet(dark=dark))
        self.sidebar.set_dark_mode(dark)
        self.sidebar.refresh_icons()
        self.display.refresh_icons()
        self.display.update_overlay_color(dark)
        self._save_config()

    # --- Processing ---

    def start_processing(self) -> None:
        if self._close_pending:
            return
        if self._process_worker and self._process_worker.isRunning():
            return
        if self._batch_worker and self._batch_worker.isRunning():
            QMessageBox.information(self, "Info", "Batch processing is running.")
            return
        if self.img_input is None:
            QMessageBox.information(self, "Info", "Please load an input image first.")
            return
        if not self._ensure_model_ready():
            return
        try:
            output_dir = self._get_output_dir()
        except OSError as e:
            QMessageBox.critical(self, "Error", f"Cannot use the output directory: {e}")
            return

        self.display.reset_view()
        self._clear_bound_output()
        # Clear stale feature maps from previous run
        with self.model_manager._state_lock:
            self.model_manager.feature_maps = []
        settings = self._gather_settings()

        worker = ProcessWorker(
            self.model_manager,
            self.img_input,
            self.input_path,
            self.img_gt,
            settings,
            output_dir,
            input_revision=self._input_revision,
            gt_path=self.gt_path,
        )
        self._process_worker = worker
        self._register_worker(worker)
        worker.progress.connect(self._on_process_progress)
        worker.image_ready.connect(self._on_process_image_ready)
        worker.metrics_ready.connect(self._on_process_metrics_ready)
        worker.finished.connect(self._on_process_finished)

        self.sidebar.set_processing_state(True)
        self.statusbar.start_timer()
        self.display.show_overlay("Processing...")
        worker.start()

    def _is_superseded_process_worker(self, active_worker: Optional[ProcessWorker]) -> bool:
        return bool(
            active_worker is not None
            and self._process_worker is not None
            and active_worker is not self._process_worker
            and self._process_worker.isRunning()
        )

    def _on_process_progress(
        self,
        value: float,
        text: str,
        worker: Optional[ProcessWorker] = None,
    ) -> None:
        if self._close_pending:
            return
        active_worker = self._resolve_sender(worker, self._process_worker)
        if self._is_superseded_process_worker(active_worker):
            return
        if (
            active_worker is not None
            and not self._is_worker_for_current_input(active_worker)
        ):
            return
        self.statusbar.set_progress(value)
        self.statusbar.set_status(text)

    def _on_process_image_ready(
        self,
        img: object,
        worker: Optional[ProcessWorker] = None,
    ) -> None:
        if self._close_pending or not isinstance(img, np.ndarray):
            return
        active_worker = self._resolve_sender(worker, self._process_worker)
        if self._is_superseded_process_worker(active_worker):
            return
        if active_worker is not None:
            if not self._is_worker_for_current_input(active_worker):
                return
            task_input_img = active_worker.img_input
            task_input_path = active_worker.input_path
            task_scale = int(active_worker.settings.get("scale", self.scale_factor))
        else:
            task_input_img = self.img_input
            task_input_path = self.input_path
            task_scale = self.scale_factor

        self._set_bound_output(img, task_input_img, task_input_path, task_scale)
        base = safe_basename(task_input_path)
        self.display.show_output(img, f"{base}_x{task_scale}.png")

    def _on_process_metrics_ready(
        self,
        metrics: dict,
        worker: Optional[ProcessWorker] = None,
    ) -> None:
        if self._close_pending or not isinstance(metrics, dict):
            return
        active_worker = self._resolve_sender(worker, self._process_worker)
        if self._is_superseded_process_worker(active_worker):
            return
        if (
            active_worker is not None
            and not self._is_worker_for_current_input(active_worker)
        ):
            return
        psnr_val = metrics.get("psnr")
        ssim_val = metrics.get("ssim")
        psnr_text = f"PSNR: {psnr_val:.2f}" if psnr_val is not None else "PSNR: --"
        ssim_text = f"SSIM: {ssim_val:.4f}" if ssim_val is not None else "SSIM: --"
        gt_src = (active_worker.gt_path if active_worker is not None else None) or self.gt_path
        gt_hint = f"GT: {os.path.basename(gt_src)}" if gt_src else ""
        self.sidebar.update_metrics(psnr_text, ssim_text, gt_hint)

    def _on_process_finished(
        self,
        success: bool,
        msg: str,
        worker: Optional[ProcessWorker] = None,
    ) -> None:
        active_worker = self._resolve_sender(worker, self._process_worker)
        superseded_by_running = self._is_superseded_process_worker(active_worker)
        batch_running = bool(self._batch_worker and self._batch_worker.isRunning())
        if (
            (
                self._process_worker is None
                or active_worker is self._process_worker
                or not self._process_worker.isRunning()
            )
            and not batch_running
        ):
            self.statusbar.stop_timer()
            self.sidebar.set_processing_state(False)
            if self._model_worker and self._model_worker.isRunning():
                self.sidebar.combo_scale.setEnabled(False)
        if self._close_pending:
            return
        if superseded_by_running or batch_running:
            if success and active_worker is not None:
                self.last_run_dir = active_worker.run_dir
            return
        if (
            active_worker is not None
            and not self._is_worker_for_current_input(active_worker)
        ):
            if success:
                self.last_run_dir = active_worker.run_dir
                prev_base = safe_basename(active_worker.input_path)
                cur_name = os.path.basename(self.input_path) if self.input_path else "current image"
                self.statusbar.set_status(
                    f"Saved {prev_base} in background; viewing {cur_name}"
                )
                self.display.set_toolbar_enabled(
                    compare=False,
                    features=False,
                    folder=self.last_run_dir is not None,
                    save=False,
                )
            elif msg != "Cancelled":
                self.statusbar.set_status(f"Previous task failed: {msg}")
            return

        if success:
            self.statusbar.set_status(msg)
            self.last_run_dir = active_worker.run_dir if active_worker else None
            self._output_feature_maps = list(self.model_manager.feature_maps)
            has_features = bool(self._output_feature_maps)
            self.display.set_toolbar_enabled(
                compare=True, features=has_features,
                folder=self.last_run_dir is not None, save=True,
            )
            bound_in = (
                self._output_input_img
                if self._output_input_img is not None
                else self.img_input
            )
            bound_out = (
                self._output_img
                if self._output_img is not None
                else self.img_output
            )
            self.sidebar.update_resolution(
                (bound_in.shape[1], bound_in.shape[0]) if bound_in is not None else None,
                (bound_out.shape[1], bound_out.shape[0]) if bound_out is not None else None,
            )
            self._update_metrics()
        else:
            self._clear_bound_output()
            if msg == "Cancelled":
                self.statusbar.set_status("Cancelled")
                self.display.show_overlay("Cancelled")
            else:
                self.statusbar.set_status("Processing failed")
                self.display.show_overlay("Processing failed")
                QMessageBox.critical(self, "Error", f"Processing failed: {msg}")

    def _cancel_processing(self) -> None:
        if self._process_worker and self._process_worker.isRunning():
            self._process_worker.requestInterruption()
            self.sidebar.set_cancel_state()
        if self._batch_worker and self._batch_worker.isRunning():
            self._batch_worker.requestInterruption()
            self.sidebar.set_cancel_state()

    # --- Batch processing ---

    def run_batch(self) -> None:
        if self._close_pending:
            return
        if self._process_worker and self._process_worker.isRunning():
            QMessageBox.information(self, "Info", "Processing is already running.")
            return
        if self._batch_worker and self._batch_worker.isRunning():
            QMessageBox.information(self, "Info", "Batch is already running.")
            return
        if not self._ensure_model_ready():
            return

        folder = QFileDialog.getExistingDirectory(self, "Select Batch Folder")
        if not folder or not os.path.isdir(folder):
            return

        try:
            names = os.listdir(folder)
        except OSError as e:
            QMessageBox.critical(self, "Error", f"Cannot read the folder: {e}")
            return
        files = sorted([
            os.path.join(folder, f) for f in names
            if f.lower().endswith(IMAGE_EXTS)
        ])
        if not files:
            QMessageBox.information(self, "Info", "No supported images found.")
            return

        try:
            batch_dir = self._get_output_dir(os.path.join("batch", timestamp_str()))
            queue_path = os.path.join(batch_dir, "batch_queue.json")
            write_json_file(queue_path, {
                "timestamp": timestamp_str(),
                "folder": folder,
                "total": len(files),
                "files": [os.path.basename(p) for p in files],
            })
        except OSError as e:
            QMessageBox.critical(self, "Error", f"Cannot use the output directory: {e}")
            return

        QMessageBox.information(
            self, "Batch", f"Found {len(files)} images.\nQueue saved to: {queue_path}"
        )

        settings = self._gather_settings()
        retry_limit = self.sidebar.spin_batch_retry.value()

        worker = BatchWorker(
            self.model_manager, files, settings, batch_dir, retry_limit,
        )
        self._batch_worker = worker
        self._register_worker(worker)
        worker.item_started.connect(self._on_batch_item_started)
        worker.item_done.connect(self._on_batch_item_done)
        worker.progress.connect(self._on_batch_progress)
        worker.finished.connect(self._on_batch_finished)

        self.sidebar.set_batch_running(True)
        self.statusbar.start_timer()
        self.display.hide_overlay()
        self.last_run_dir = batch_dir
        worker.start()

    def _on_batch_progress(
        self,
        value: float,
        text: str,
        worker: Optional[BatchWorker] = None,
    ) -> None:
        if self._close_pending:
            return
        active_worker = self._resolve_sender(worker, self._batch_worker)
        if (
            active_worker is not None
            and self._batch_worker is not None
            and active_worker is not self._batch_worker
            and self._batch_worker.isRunning()
        ):
            return
        self.statusbar.set_progress(value)
        self.statusbar.set_status(text)

    def _on_batch_item_started(self, idx: int, total: int, filename: str) -> None:
        if self._close_pending:
            return
        self.statusbar.set_status(f"Batch {idx + 1}/{total}: {filename}")

    def _on_batch_item_done(self, idx: int, total: int) -> None:
        if self._close_pending:
            return
        self.statusbar.set_progress((idx + 1) / total)

    def _on_batch_finished(
        self,
        success: bool,
        msg: str,
        errors: list,
        worker: Optional[BatchWorker] = None,
    ) -> None:
        active_worker = self._resolve_sender(worker, self._batch_worker)
        superseded_batch = bool(
            active_worker is not None
            and self._batch_worker is not None
            and active_worker is not self._batch_worker
            and self._batch_worker.isRunning()
        )
        process_running = bool(
            self._process_worker and self._process_worker.isRunning()
        )
        if not superseded_batch and not process_running:
            self.statusbar.stop_timer()
            self.sidebar.set_batch_running(False)
            if self._model_worker and self._model_worker.isRunning():
                self.sidebar.combo_scale.setEnabled(False)
        if self._close_pending or superseded_batch or process_running:
            return
        self.statusbar.set_status(msg)
        self.display.set_toolbar_enabled(folder=self.last_run_dir is not None)
        warnings = list(getattr(active_worker, "warnings", []))
        warning_text = "\n".join(warnings[:10])
        cancelled = not success and msg == "Batch cancelled"
        title = "Batch Cancelled" if cancelled else "Batch Complete"
        if errors:
            error_text = "\n".join(errors[:10])
            text = f"{len(errors)} errors:\n{error_text}"
            if cancelled:
                text = f"{msg}\n\n{text}"
            if warnings:
                text += f"\n\n{len(warnings)} skipped steps:\n{warning_text}"
            QMessageBox.warning(self, title if cancelled else "Batch Errors", text)
        elif warnings:
            QMessageBox.warning(self, title, f"{msg}\n\n{warning_text}")
        else:
            QMessageBox.information(self, title, msg)

    # --- Save / Export ---

    def save_comparison(self) -> None:
        sr_img = self._output_img if self._output_img is not None else self.img_output
        if sr_img is None:
            return
        if self._output_input_img is not None:
            lr_img = self._output_input_img
            src_path = self._output_input_path
            scale = (
                self._output_scale
                if self._output_scale is not None
                else self.scale_factor
            )
        else:
            if self.img_input is None:
                return
            lr_img = self.img_input
            src_path = self.input_path
            scale = self.scale_factor

        lr_snap = lr_img.copy()
        sr_snap = sr_img.copy()
        base_name = safe_basename(src_path)
        scale_snap = int(scale)

        try:
            sr_h, sr_w = sr_snap.shape[:2]
            lr_up = cv2.resize(lr_snap, (sr_w, sr_h), interpolation=cv2.INTER_CUBIC)
            preview = np.hstack([lr_up, sr_snap])
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Preview failed: {e}")
            return

        dlg = PreviewDialog(
            self, "Comparison Preview", preview,
            "Preview: LR (upscaled) | SR", "Save Comparison",
        )

        def on_save(dialog):
            try:
                out_dir = self._get_output_dir(f"compare/{base_name}_{timestamp_str()}")
                pair_path, grid_path = make_comparison_images(
                    lr_snap, sr_snap, scale_snap, base_name, out_dir,
                )
                QMessageBox.information(
                    self, "Saved", f"Saved:\n{pair_path}\n{grid_path}"
                )
                dialog.accept()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Save failed: {e}")

        dlg.set_save_callback(on_save)
        dlg.exec()

    def export_features(self) -> None:
        sr_img = self._output_img if self._output_img is not None else self.img_output
        if sr_img is None and not self._output_feature_maps:
            QMessageBox.information(self, "Info", "No feature maps captured.")
            return
        feature_maps = (
            list(self._output_feature_maps)
            if self._output_feature_maps
            else list(self.model_manager.feature_maps)
        )
        if not feature_maps:
            QMessageBox.information(self, "Info", "No feature maps captured.")
            return
        src_path = (
            self._output_input_path
            if self._output_input_path is not None
            else self.input_path
        )
        scale_snap = (
            self._output_scale
            if self._output_scale is not None
            else self.scale_factor
        )
        base_name = safe_basename(src_path)
        grids = [tensor_to_grid_image(t) for _, t in feature_maps]
        grids = [g for g in grids if g is not None]
        if not grids:
            QMessageBox.information(self, "Info", "No feature grids generated.")
            return

        dlg = PreviewDialog(
            self, "Feature Preview", grids[0],
            f"Captured feature maps: {len(grids)}", "Save All",
        )

        def on_save(dialog):
            try:
                out_dir = self._get_output_dir(f"features/{base_name}_{timestamp_str()}")
                saved = save_feature_grids(
                    feature_maps, base_name, scale_snap, out_dir,
                )
                QMessageBox.information(self, "Saved", f"Feature grids saved: {len(saved)}")
                dialog.accept()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Export failed: {e}")

        dlg.set_save_callback(on_save)
        dlg.exec()

    def save_result(self) -> None:
        sr_img = self._output_img if self._output_img is not None else self.img_output
        if sr_img is None:
            return
        sr_snap = sr_img.copy()
        src_path = (
            self._output_input_path
            if self._output_input_path is not None
            else self.input_path
        )
        scale_snap = (
            self._output_scale
            if self._output_scale is not None
            else self.scale_factor
        )
        default_name = f"{safe_basename(src_path)}_x{scale_snap}.png"

        dlg = PreviewDialog(
            self, "Result Preview", sr_snap, "", "Save As",
        )

        def on_save(dialog):
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Result", default_name,
                "PNG (*.png);;JPG (*.jpg);;WebP (*.webp);;TIFF (*.tiff);;BMP (*.bmp)",
            )
            if not path:
                return
            try:
                save_image(path, sr_snap)
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Save failed: {e}")
                return
            QMessageBox.information(self, "Saved", "Image saved successfully")
            dialog.accept()

        dlg.set_save_callback(on_save)
        dlg.exec()

    def open_output_folder(self) -> None:
        if not self.last_run_dir:
            return
        resolved = os.path.realpath(self.last_run_dir)
        if not os.path.isdir(resolved):
            QMessageBox.critical(self, "Error", "Directory not found.")
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(resolved)
            elif sys.platform == "darwin":
                subprocess.run(["open", resolved], check=False)
            else:
                subprocess.run(["xdg-open", resolved], check=False)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Open folder failed: {e}")

    # --- Utility ---

    def _gather_settings(self) -> Dict[str, Any]:
        return {
            "scale": self.scale_factor,
            "face_enhance": self._face_enhance,
            "face_blend": self._face_blend,
            "natural_blend": self._natural_blend,
            "texture_boost": self._texture_boost,
            "film_grain": self._film_grain,
            "scratch_repair": self._scratch_repair,
        }

    def _get_output_dir(self, subdir: str = "") -> str:
        if self.default_output_dir:
            base = self.default_output_dir
        else:
            base = os.path.join(
                os.path.dirname(self.project_dir), "outputs"
            )
        if subdir:
            out = os.path.join(base, subdir)
        else:
            out = base
        ensure_dir(out)
        return out

    def _update_metrics(self) -> None:
        sr_img = self._output_img if self._output_img is not None else self.img_output
        if sr_img is None or self.img_gt is None:
            return
        if (
            self._output_input_path is not None
            and self.input_path != self._output_input_path
        ):
            return
        try:
            result = calculate_metrics(sr_img, self.img_gt)
            psnr_text = f"PSNR: {result['psnr']:.2f}" if result["psnr"] is not None else "PSNR: --"
            ssim_text = f"SSIM: {result['ssim']:.4f}" if result["ssim"] is not None else "SSIM: --"
            self.sidebar.update_metrics(psnr_text, ssim_text, f"GT: {os.path.basename(self.gt_path or '')}")
        except Exception as e:
            logger.warning("Metrics calculation failed: %s", e)

    def _auto_tune_parameters(self) -> None:
        if self.img_input is None:
            return
        try:
            metrics = estimate_image_metrics(self.img_input)
            sharpness_norm = clamp_value((metrics["lap_var"] - 20.0) / 380.0, 0.0, 1.0)
            noise_norm = clamp_value((metrics["noise_sigma"] - 2.0) / 18.0, 0.0, 1.0)
            contrast_norm = clamp_value((metrics["contrast"] - 20.0) / 60.0, 0.0, 1.0)
            edge_norm = clamp_value((metrics["edge_density"] - 0.02) / 0.08, 0.0, 1.0)

            fb = clamp_value(0.6 + sharpness_norm * 0.2 - noise_norm * 0.1, 0.4, 0.9)
            nb = clamp_value(0.03 + noise_norm * 0.07 + (1.0 - contrast_norm) * 0.05, 0.0, 0.12)
            tb = clamp_value(
                0.10 + (1.0 - sharpness_norm) * 0.18 + edge_norm * 0.06 - noise_norm * 0.08,
                0.0, 0.35,
            )
            if edge_norm > 0.25:
                nb = 0.0
                tb = 0.0
            fg = clamp_value(
                0.03 + (1.0 - edge_norm) * 0.12 + (1.0 - contrast_norm) * 0.08, 0.0, 0.5
            )

            self._face_blend = fb
            self._natural_blend = nb
            self._texture_boost = tb
            self._film_grain = fg
            self.sidebar.set_slider_values(fb, nb, tb, fg)
            self.statusbar.set_status("Auto tuned")
        except Exception as e:
            logger.warning("Auto tune failed: %s", e)

    def closeEvent(self, event) -> None:
        workers = self._get_all_workers()
        running = [w for w in workers if w.isRunning()]

        for w in running:
            self._track_worker_finished(w)
            if hasattr(w, "requestInterruption"):
                w.requestInterruption()

        for w in running:
            w.wait(100)

        still_running = [w for w in workers if w.isRunning()]
        if still_running:
            event.ignore()
            self._close_pending = True
            self.sidebar.set_cancel_state()
            self.sidebar.setEnabled(False)
            self.display.set_toolbar_enabled(
                compare=False, features=False, folder=False, save=False,
            )
            self.statusbar.set_status(
                "Closing... waiting for background tasks to finish."
            )
            return

        self._close_pending = False
        self._active_workers = []
        self.statusbar.stop_timer()
        self.model_manager.cleanup()
        event.accept()


def main() -> None:
    """应用入口。"""
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
