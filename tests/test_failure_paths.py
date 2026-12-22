"""Failure-path tests for gui_pyside: errors must be reported and must never lose results.

Uses the Qt/torch stubs of test_gui_pyside_app, so no GUI, GPU or weights are needed.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import types
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np

import test_gui_pyside_app as harness

SETTINGS: Dict[str, Any] = {
    "scale": 4,
    "face_enhance": False,
    "scratch_repair": False,
    "natural_blend": 0.0,
    "texture_boost": 0.0,
    "film_grain": 0.0,
}


def setUpModule() -> None:
    harness.setUpModule()


def tearDownModule() -> None:
    harness.tearDownModule()


def _record_finished(worker: Any) -> List[tuple]:
    outcomes: List[tuple] = []
    worker.finished.connect(lambda *args: outcomes.append(args))
    return outcomes


class FailurePathTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        widgets = sys.modules["PySide6.QtWidgets"]
        widgets.QMessageBox.calls.clear()
        widgets.QDialog.instances.clear()
        widgets.QDialog.auto_trigger_save = False
        self.addCleanup(setattr, widgets.QDialog, "auto_trigger_save", False)
        self.widgets = widgets
        # A regular file used as a folder: creating anything below it always fails.
        self.unusable_dir = os.path.join(self.tmp, "not_a_folder")
        with open(self.unusable_dir, "w", encoding="utf-8"):
            pass

    def image(self, name: str, value: int = 90) -> str:
        path = os.path.join(self.tmp, name)
        harness.utils_mod.save_image(path, np.full((8, 8, 3), value, dtype=np.uint8))
        return path

    def process_worker(self, path: str, out_dir: str, **settings: Any) -> Any:
        return harness.workers_mod.ProcessWorker(
            harness.FakeModelManager(4),
            np.full((8, 8, 3), 90, dtype=np.uint8),
            path,
            None,
            {**SETTINGS, **settings},
            out_dir,
        )

    def window(self) -> Any:
        manager = harness.FakeModelManager(4)
        with patch.object(harness.main_mod, "ModelManager", return_value=manager):
            win = harness.main_mod.MainWindow()
        win.config_path = os.path.join(self.tmp, "output_config.json")
        win.default_output_dir = os.path.join(self.tmp, "outputs")
        win._model_worker._running = False
        win._model_worker.finished.emit(True, "Model x4 loaded")
        return win

    def open_image(self, win: Any, name: str = "photo.png") -> None:
        self.widgets.QFileDialog.next_open_file = (self.image(name), "")
        win.open_image()

    def finish_run(self, win: Any) -> None:
        win.start_processing()
        win._process_worker._running = False
        win._process_worker.run()

    def message_kinds(self) -> List[str]:
        return [kind for kind, _title, _text in self.widgets.QMessageBox.calls]


class TestUnusableOutputFolder(FailurePathTestCase):
    def test_process_worker_reports_failure_instead_of_escaping_run(self) -> None:
        worker = self.process_worker(os.path.join(self.tmp, "a.png"), self.unusable_dir)
        outcomes = _record_finished(worker)
        worker.run()
        self.assertEqual(len(outcomes), 1)
        self.assertFalse(outcomes[0][0])
        self.assertTrue(outcomes[0][1])

    def test_batch_worker_reports_failure_instead_of_escaping_run(self) -> None:
        worker = harness.workers_mod.BatchWorker(
            harness.FakeModelManager(4),
            [self.image("a.png")],
            SETTINGS,
            os.path.join(self.unusable_dir, "batch"),
        )
        outcomes = _record_finished(worker)
        worker.run()
        self.assertEqual(len(outcomes), 1)
        self.assertFalse(outcomes[0][0])
        self.assertEqual(len(outcomes[0][2]), 1)

    def test_start_shows_error_and_keeps_previous_result(self) -> None:
        win = self.window()
        self.open_image(win)
        self.finish_run(win)
        previous = win._output_img
        self.assertIsNotNone(previous)
        first_worker = win._process_worker

        win.default_output_dir = os.path.join(self.unusable_dir, "out")
        win.start_processing()

        self.assertEqual(self.message_kinds(), ["critical"])
        self.assertIs(win._output_img, previous)
        self.assertIs(win._process_worker, first_worker)
        self.assertTrue(win.sidebar.btn_start.isEnabled())

    def test_run_batch_shows_error_and_stays_unlocked(self) -> None:
        win = self.window()
        folder = os.path.join(self.tmp, "batch_in")
        os.makedirs(folder)
        self.image(os.path.join("batch_in", "p.png"))
        self.widgets.QFileDialog.next_dir = folder
        win.default_output_dir = os.path.join(self.unusable_dir, "out")
        win.run_batch()
        self.assertEqual(self.message_kinds(), ["critical"])
        self.assertIsNone(win._batch_worker)
        self.assertTrue(win.sidebar.btn_batch.isEnabled())


class TestResultIsNeverLost(FailurePathTestCase):
    def test_file_name_with_space_before_extension_is_saved(self) -> None:
        worker = self.process_worker(os.path.join(self.tmp, "photo .jpg"), self.tmp)
        outcomes = _record_finished(worker)
        worker.run()
        self.assertEqual(outcomes, [(True, "Done (x4)")])
        self.assertTrue(os.path.isfile(worker.output_path))
        self.assertEqual(os.path.basename(worker.output_path), "photo _x4.png")

    def _run_with_failing_write(self, target: str, suffix: str) -> Any:
        workers = harness.workers_mod
        real = getattr(workers, target)

        def _fail_on_suffix(path: str, payload: Any) -> Any:
            if path.endswith(suffix):
                raise OSError("disk full")
            return real(path, payload)

        worker = self.process_worker(os.path.join(self.tmp, "q.png"), self.tmp)
        outcomes = _record_finished(worker)
        with patch.object(workers, target, side_effect=_fail_on_suffix):
            worker.run()
        self.assertTrue(os.path.isfile(worker.output_path))
        self.assertEqual(len(outcomes), 1)
        return worker, outcomes[0]

    def test_input_snapshot_failure_does_not_fail_a_saved_run(self) -> None:
        worker, (ok, status) = self._run_with_failing_write("save_image", "_input.png")
        self.assertTrue(ok)
        self.assertIn("snapshot", status)
        with open(os.path.join(worker.run_dir, "run_log.json"), encoding="utf-8") as handle:
            log = json.load(handle)
        self.assertEqual(len(log["warnings"]), 1)

    def test_run_log_failure_does_not_fail_a_saved_run(self) -> None:
        _worker, (ok, status) = self._run_with_failing_write("write_json_file", "run_log.json")
        self.assertTrue(ok)
        self.assertIn("log", status)

    def test_batch_save_failure_retries_only_the_save(self) -> None:
        workers = harness.workers_mod
        manager = harness.FakeModelManager(4)
        out_dir = os.path.join(self.tmp, "batch_out")
        real = workers.save_image
        attempts: List[str] = []

        def _fail_once(path: str, img: np.ndarray) -> str:
            attempts.append(path)
            if len(attempts) == 1:
                raise OSError("disk full")
            return real(path, img)

        worker = workers.BatchWorker(manager, [self.image("a.png")], SETTINGS, out_dir)
        outcomes = _record_finished(worker)
        with patch.object(workers, "save_image", side_effect=_fail_once):
            worker.run()
        self.assertEqual(outcomes, [(True, "Batch complete: 1 images", [])])
        self.assertEqual(len(manager.enhance_calls), 1)
        self.assertEqual(os.listdir(out_dir), ["a_x4.png"])

    def test_failed_save_keeps_existing_file_and_leaves_no_partial_file(self) -> None:
        utils = harness.utils_mod
        folder = os.path.join(self.tmp, "keep")
        os.makedirs(folder)
        target = os.path.join(folder, "result.png")
        utils.save_image(target, np.full((4, 4, 3), 7, dtype=np.uint8))
        with patch.object(utils.os, "replace", side_effect=OSError("locked")):
            with self.assertRaises(OSError):
                utils.save_image(target, np.full((4, 4, 3), 200, dtype=np.uint8))
        self.assertEqual(os.listdir(folder), ["result.png"])
        self.assertEqual(int(utils.read_image(target)[0, 0, 0]), 7)

    def test_save_waits_for_a_briefly_locked_file(self) -> None:
        utils = harness.utils_mod
        real, attempts = os.replace, []

        def _locked_twice(src: str, dst: str) -> None:
            attempts.append(src)
            if len(attempts) < 3:
                raise PermissionError(13, "in use")
            real(src, dst)

        target = os.path.join(self.tmp, "locked.png")
        with patch.object(utils.os, "replace", side_effect=_locked_twice), patch(
            "time.sleep"
        ):
            utils.save_image(target, np.full((4, 4, 3), 9, dtype=np.uint8))
        self.assertEqual(int(utils.read_image(target)[0, 0, 0]), 9)
        # A temporary name longer than the outputs could exceed the Windows path limit.
        self.assertLessEqual(len(os.path.basename(attempts[0])), len("a_x4.png"))

    def test_save_as_failure_is_shown_and_dialog_stays_open(self) -> None:
        win = self.window()
        self.open_image(win)
        self.finish_run(win)
        self.widgets.QFileDialog.next_save_file = (os.path.join(self.unusable_dir, "x.png"), "")
        self.widgets.QDialog.auto_trigger_save = True
        win.save_result()
        self.assertEqual(self.message_kinds(), ["critical"])
        self.assertFalse(self.widgets.QDialog.instances[-1].accepted)


class TestBatchErrorsAndCancel(FailurePathTestCase):
    def test_unreadable_image_is_reported_and_the_rest_still_runs(self) -> None:
        broken = os.path.join(self.tmp, "broken.png")
        with open(broken, "wb") as handle:
            handle.write(b"not an image")
        out_dir = os.path.join(self.tmp, "out")
        worker = harness.workers_mod.BatchWorker(
            harness.FakeModelManager(4), [broken, self.image("good.png")], SETTINGS, out_dir
        )
        outcomes = _record_finished(worker)
        with self.assertLogs(harness.workers_mod.logger, "ERROR"):
            worker.run()
        self.assertEqual(
            outcomes,
            [(False, "Batch done with 1 errors", ["broken.png: Failed to read: broken.png"])],
        )
        self.assertEqual(os.listdir(out_dir), ["good_x4.png"])

    def test_cancel_during_upscale_skips_the_later_stages(self) -> None:
        worker = self.process_worker(
            os.path.join(self.tmp, "c.png"), self.tmp, face_enhance=True
        )
        manager = worker.model_manager
        real_enhance = manager.enhance

        def _cancelled_meanwhile(*args: Any, **kwargs: Any) -> Any:
            worker.requestInterruption()
            return real_enhance(*args, **kwargs)

        manager.enhance = _cancelled_meanwhile
        outcomes = _record_finished(worker)
        worker.run()
        self.assertEqual(outcomes, [(False, "Cancelled")])
        self.assertEqual(manager.load_face_calls, [])
        self.assertFalse(os.path.exists(worker.output_path))


class TestSkippedStepsAreReported(FailurePathTestCase):
    def test_cancelled_batch_keeps_cancellation_and_warnings(self) -> None:
        win = self.window()
        worker = harness.workers_mod.BatchWorker(win.model_manager, [], SETTINGS, self.tmp)
        worker.warnings = ["a.png: extra step skipped"]
        win._batch_worker = worker
        for errors in ([], ["b.png: bad file"]):
            win._on_batch_finished(False, "Batch cancelled", errors, worker)
            kind, title, text = self.widgets.QMessageBox.calls[-1]
            self.assertEqual(kind, "warning")
            self.assertIn("cancel", title.lower())
            self.assertIn("extra step skipped", text)
            if errors:
                self.assertIn("bad file", text)

    def test_no_scratches_and_no_faces_are_not_reported_as_applied(self) -> None:
        manager = harness.FakeModelManager(4)
        manager.scratch_model = object()
        manager.enhance_faces = lambda img, bg: (bg, False)
        report = {}
        with patch.object(harness.processing_mod, "predict_scratch_mask", return_value=np.zeros((8, 8), np.uint8)):
            _, _, used_faces = harness.workers_mod._run_restoration_pipeline(
                manager, np.full((8, 8, 3), 100, np.uint8),
                {**SETTINGS, "scratch_repair": True, "face_enhance": True}, report=report,
            )
        self.assertFalse(report["scratch_repair_applied"])
        self.assertFalse(report["face_enhance_applied"])
        self.assertFalse(used_faces)

    def test_batch_reports_skipped_face_enhancement(self) -> None:
        manager = harness.FakeModelManager(4)
        manager.load_face_enhancer = _raise_missing_gfpgan
        worker = harness.workers_mod.BatchWorker(
            manager,
            [self.image("a.png"), self.image("b.png")],
            {**SETTINGS, "face_enhance": True},
            os.path.join(self.tmp, "out"),
        )
        outcomes = _record_finished(worker)
        with self.assertLogs(harness.workers_mod.logger, "WARNING"):
            worker.run()
        ok, message, errors = outcomes[0]
        self.assertTrue(ok)
        self.assertEqual(errors, [])
        self.assertEqual(message, "Batch complete: 2 images, 2 with skipped steps")
        self.assertEqual(len(worker.warnings), 2)
        self.assertIn("a.png", worker.warnings[0])
        self.assertIn("gfpgan not installed", worker.warnings[0])

    def test_window_shows_batch_warnings(self) -> None:
        win = self.window()
        worker = harness.workers_mod.BatchWorker(win.model_manager, [], SETTINGS, self.tmp)
        worker.warnings = ["a.png: Face enhancement skipped: gfpgan not installed"]
        win._batch_worker = worker
        win._on_batch_finished(True, "Batch complete", [], worker)
        kind, _title, text = self.widgets.QMessageBox.calls[-1]
        self.assertEqual(kind, "warning")
        self.assertIn("gfpgan not installed", text)

    def test_missing_scratch_model_is_reported_and_logged(self) -> None:
        worker = self.process_worker(
            os.path.join(self.tmp, "s.png"), self.tmp, scratch_repair=True
        )
        worker.model_manager.load_scratch_model_if_needed = lambda: None
        outcomes = _record_finished(worker)
        worker.run()
        self.assertTrue(outcomes[0][0])
        self.assertIn("Scratch repair skipped", outcomes[0][1])
        with open(os.path.join(worker.run_dir, "run_log.json"), encoding="utf-8") as handle:
            log = json.load(handle)
        self.assertTrue(log["scratch_repair"])
        self.assertFalse(log["scratch_repair_applied"])

    def _load_scratch(self, load_state_dict: Any) -> Any:
        processing = harness.processing_mod
        path = os.path.join(self.tmp, "scratch.pth")
        with open(path, "wb") as handle:
            handle.write(b"stub")

        class _Net:
            def __init__(self) -> None:
                self.load_state_dict = load_state_dict

            def to(self, _device: Any) -> "_Net":
                return self

            def eval(self) -> "_Net":
                return self

        with patch.object(processing, "ScratchUNet", _Net):
            return processing.load_scratch_model(path, "cpu")

    def test_scratch_weights_with_missing_layers_are_rejected(self) -> None:
        def _missing(_state: Any, strict: bool = True) -> Any:
            return types.SimpleNamespace(missing_keys=["out.weight"], unexpected_keys=[])

        with self.assertLogs(harness.processing_mod.logger, "WARNING"):
            self.assertIsNone(self._load_scratch(_missing))

    def test_scratch_weights_with_wrong_shapes_are_rejected(self) -> None:
        def _wrong_shape(_state: Any, strict: bool = True) -> Any:
            raise RuntimeError("size mismatch for out.weight")

        with self.assertLogs(harness.processing_mod.logger, "WARNING"):
            self.assertIsNone(self._load_scratch(_wrong_shape))

    def test_scratch_weights_with_only_extra_keys_still_load(self) -> None:
        def _extra(_state: Any, strict: bool = True) -> Any:
            if strict:
                raise RuntimeError("unexpected key")
            return types.SimpleNamespace(missing_keys=[], unexpected_keys=["epoch"])

        self.assertIsNotNone(self._load_scratch(_extra))


class TestModelSwitchFailure(FailurePathTestCase):
    def _manager_with_x4(self) -> Any:
        folder = os.path.join(self.tmp, "weights")
        os.makedirs(folder)
        with open(os.path.join(folder, "RealESRGAN_x4plus.pth"), "wb") as handle:
            handle.write(b"stub")
        manager = harness.models_mod.ModelManager(
            sys.modules["torch"].device("cpu"), folder
        )
        manager.load_esrgan(4)
        return manager

    def test_missing_weights_keep_the_loaded_model(self) -> None:
        manager = self._manager_with_x4()
        loaded = manager.upsampler
        with self.assertRaises(FileNotFoundError):
            manager.load_esrgan(2)
        self.assertIs(manager.upsampler, loaded)
        self.assertEqual(manager.upsampler.scale, 4)

    def test_unreadable_weights_keep_the_loaded_model(self) -> None:
        manager = self._manager_with_x4()
        loaded, model = manager.upsampler, manager.model
        with open(os.path.join(manager.model_folder, "RealESRGAN_x2plus.pth"), "wb"):
            pass
        with patch.object(
            harness.models_mod, "TiledRealESRGANer", side_effect=RuntimeError("bad")
        ):
            with self.assertRaises(RuntimeError):
                manager.load_esrgan(2)
        self.assertIs(manager.upsampler, loaded)
        self.assertIs(manager.model, model)

    def test_window_returns_to_the_loaded_scale(self) -> None:
        win = self.window()
        win.model_manager.load_esrgan = _raise_missing_weights
        win.sidebar.combo_scale.setCurrentText("x2")
        self.assertEqual(win.scale_factor, 2)
        win._model_worker._running = False
        with self.assertLogs(harness.workers_mod.logger, "ERROR"):
            win._model_worker.run()
        self.assertEqual(self.message_kinds(), ["critical"])
        self.assertEqual(win.scale_factor, 4)
        self.assertEqual(win.sidebar.combo_scale.currentText(), "x4")
        # The reset itself must not start another load.
        self.assertFalse(win._model_worker.isRunning())

    def test_start_without_any_model_reloads_it(self) -> None:
        win = self.window()
        self.open_image(win)
        win.model_manager.upsampler = None
        failed_worker = win._model_worker
        win.start_processing()
        self.assertIsNot(win._model_worker, failed_worker)
        self.assertTrue(win._model_worker.isRunning())
        self.assertNotIn("still loading", self.widgets.QMessageBox.calls[-1][2])


class TestWorkerTracking(FailurePathTestCase):
    def test_every_new_worker_is_tracked_even_when_an_id_is_reused(self) -> None:
        win = self.window()
        untracked = 0
        for _ in range(30):
            worker = harness.workers_mod.ModelLoadWorker(win.model_manager, 4)
            win._register_worker(worker)
            untracked += win._on_tracked_worker_finished not in worker.finished._slots
            win._active_workers = []
            del worker
            gc.collect()
        self.assertEqual(untracked, 0)

    def test_registering_twice_connects_once(self) -> None:
        win = self.window()
        worker = harness.workers_mod.ModelLoadWorker(win.model_manager, 4)
        connected: List[Any] = []
        with patch.object(worker.finished, "connect", side_effect=connected.append):
            win._register_worker(worker)
            win._register_worker(worker)
        self.assertEqual(len(connected), 1)


def _raise_missing_gfpgan(_scale: int) -> None:
    raise ImportError("gfpgan not installed")


def _raise_missing_weights(_scale: int) -> None:
    raise FileNotFoundError("Model file not found: RealESRGAN_x2plus.pth")


if __name__ == "__main__":
    unittest.main()
