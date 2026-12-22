import contextlib
import importlib.util
import os
import queue
import re
import sys
import threading
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import matplotlib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ESRGAN_GUI_PATH = REPO_ROOT / "esrgan_gui.py"
CN_EVAL_PATH = REPO_ROOT / "Quantitative assessment and frequency domain analysis.py"
EN_EVAL_PATH = REPO_ROOT / "(英)Quantitative assessment and frequency domain analysis.py"


def _load_module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_optional_dep_stubs() -> dict:
    """Create lightweight scoped stubs for missing ML/scientific packages."""
    torch_stub = types.ModuleType("torch")
    cuda_stub = types.SimpleNamespace(is_available=lambda: False)
    torch_stub.cuda = cuda_stub
    torch_stub.device = lambda name: name
    torch_stub.no_grad = contextlib.nullcontext

    tv_stub = types.ModuleType("torchvision")
    transforms_stub = types.ModuleType("torchvision.transforms")
    transforms_stub.Compose = lambda steps: (lambda x: x)
    transforms_stub.ToTensor = lambda: (lambda x: x)
    transforms_stub.Normalize = lambda mean, std: (lambda x: x)
    tv_stub.transforms = transforms_stub

    lpips_stub = types.ModuleType("lpips")

    def _raise_lpips(*_args, **_kwargs):
        raise RuntimeError("stubbed lpips unavailable offline")

    lpips_stub.LPIPS = _raise_lpips

    pfid_stub = types.ModuleType("pytorch_fid")
    fid_score_stub = types.ModuleType("pytorch_fid.fid_score")
    fid_score_stub.calculate_fid_given_paths = lambda *_a, **_kw: 12.34
    pfid_stub.fid_score = fid_score_stub

    scipy_stub = types.ModuleType("scipy")
    scipy_stub.fftpack = np.fft

    return {
        "torch": torch_stub,
        "torchvision": tv_stub,
        "torchvision.transforms": transforms_stub,
        "lpips": lpips_stub,
        "pytorch_fid": pfid_stub,
        "pytorch_fid.fid_score": fid_score_stub,
        "scipy": scipy_stub,
        "scipy.fftpack": np.fft,
    }


class _FakeUpsampler:
    def __init__(self, fill_value: int, scale: int = 2):
        self.fill_value = int(fill_value)
        self.scale = int(scale)

    def enhance(self, img: np.ndarray, outscale: int = 2):
        s = int(outscale or self.scale)
        h, w = img.shape[:2]
        out = np.full((h * s, w * s, 3), self.fill_value, dtype=np.uint8)
        return out, None


class TestLegacyAndEvalFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_backend = matplotlib.get_backend()
        matplotlib.use("Agg", force=True)
        cls.esrgan_gui = _load_module_from_path("_test_esrgan_gui_mod", ESRGAN_GUI_PATH)
        cls.cn_eval = _load_module_from_path("_test_cn_eval_mod", CN_EVAL_PATH)
        cls.en_eval = _load_module_from_path("_test_en_eval_mod", EN_EVAL_PATH)

    @classmethod
    def tearDownClass(cls):
        try:
            matplotlib.use(cls._orig_backend, force=True)
        except Exception:
            pass

    def test_scoped_stubs_restore_sys_modules_cleanly(self):
        before_keys = set(sys.modules.keys())
        stubs = _build_optional_dep_stubs()
        with patch.dict(sys.modules, stubs):
            gui_mod = _load_module_from_path("_scoped_esrgan_gui", ESRGAN_GUI_PATH)
            cn_mod = _load_module_from_path("_scoped_cn_eval", CN_EVAL_PATH)
            en_mod = _load_module_from_path("_scoped_en_eval", EN_EVAL_PATH)
            self.assertTrue(callable(gui_mod.resolve_gt_path))
            self.assertIsNotNone(cn_mod.QuantitativeEvaluator())
            self.assertIsNotNone(en_mod.QuantitativeEvaluator())
        after_keys = set(sys.modules.keys())
        self.assertEqual(before_keys, after_keys)

    def test_non_overwrite_four_consecutive_runs_preserve_all_outputs(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lr_dir = tmp_path / "LR"
            sr_dir = tmp_path / "SR"
            eval_dir = tmp_path / "eval"
            lr_dir.mkdir()
            sr_dir.mkdir()
            eval_dir.mkdir()

            lr_img = np.full((8, 8, 3), 25, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(lr_dir / "sample.png"), lr_img))

            cfg = self.esrgan_gui.SRConfig(
                lr_dir=str(lr_dir),
                sr_dir=str(sr_dir),
                gt_dir="",
                eval_dir=str(eval_dir),
                realesrgan_model_path="dummy.pth",
                scale_factor=2,
                save_overwrite=False,
            )

            expected_values = [40, 90, 140, 190]
            saved_paths = []
            csv_paths = []

            for fill_val in expected_values:
                msg_q = queue.Queue()
                stop_event = threading.Event()
                worker = self.esrgan_gui.SuperResolutionWorker(cfg, msg_q, stop_event)
                with patch.object(
                    worker,
                    "_init_models",
                    return_value=(_FakeUpsampler(fill_val, scale=2), None),
                ):
                    worker.run()

                self.assertEqual(len(worker.processed_paths), 1)
                saved_paths.append(Path(worker.processed_paths[0]))
                self.assertIsNotNone(worker.auto_csv_path)
                csv_paths.append(Path(worker.auto_csv_path))

            expected_names = [
                "sample.png",
                "sample_sr.png",
                "sample_sr_1.png",
                "sample_sr_2.png",
            ]
            self.assertEqual([p.name for p in saved_paths], expected_names)

            for path, expected_val in zip(saved_paths, expected_values):
                self.assertTrue(path.is_file(), f"Missing output {path}")
                loaded = cv2.imread(str(path))
                self.assertIsNotNone(loaded)
                self.assertEqual(int(loaded[0, 0, 0]), expected_val)

            # Verify CSV files did not overwrite one another either
            self.assertEqual(len({p.resolve() for p in csv_paths}), 4)
            for cp in csv_paths:
                self.assertTrue(cp.is_file())

    def test_non_overwrite_avoids_intra_batch_target_collisions(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lr_dir = tmp_path / "LR"
            sr_dir = tmp_path / "SR"
            lr_dir.mkdir()
            sr_dir.mkdir()

            # Pre-existing SR/photo.png before batch starts
            self.assertTrue(
                cv2.imwrite(str(sr_dir / "photo.png"), np.full((8, 8, 3), 11, dtype=np.uint8))
            )
            # Two inputs in the same batch that would collide on photo_sr.png
            self.assertTrue(
                cv2.imwrite(str(lr_dir / "photo.png"), np.full((4, 4, 3), 50, dtype=np.uint8))
            )
            self.assertTrue(
                cv2.imwrite(str(lr_dir / "photo_sr.png"), np.full((4, 4, 3), 80, dtype=np.uint8))
            )

            cfg = self.esrgan_gui.SRConfig(
                lr_dir=str(lr_dir),
                sr_dir=str(sr_dir),
                gt_dir="",
                eval_dir="",
                realesrgan_model_path="dummy.pth",
                scale_factor=2,
                save_overwrite=False,
            )
            msg_q = queue.Queue()
            stop_event = threading.Event()
            worker = self.esrgan_gui.SuperResolutionWorker(cfg, msg_q, stop_event)

            class _EchoUpsampler:
                def enhance(self, img, outscale=2):
                    val = int(img[0, 0, 0]) + 100
                    return np.full((8, 8, 3), val, dtype=np.uint8), None

            with patch.object(worker, "_init_models", return_value=(_EchoUpsampler(), None)):
                worker.run()

            self.assertEqual(len(worker.processed_paths), 2)
            self.assertEqual(len({Path(p).resolve() for p in worker.processed_paths}), 2)
            # Pre-existing SR/photo.png stays untouched at intensity 11
            orig = cv2.imread(str(sr_dir / "photo.png"))
            self.assertEqual(int(orig[0, 0, 0]), 11)
            # Both new batch outputs exist with distinct intensities
            out_vals = sorted(int(cv2.imread(p)[0, 0, 0]) for p in worker.processed_paths)
            self.assertEqual(out_vals, [150, 180])

    def test_overwrite_mode_never_replaces_the_input_originals(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "photos"
            folder.mkdir()
            original = folder / "scan.png"
            self.assertTrue(cv2.imwrite(str(original), np.full((8, 8, 3), 25, dtype=np.uint8)))
            cfg = self.esrgan_gui.SRConfig(
                lr_dir=str(folder),
                sr_dir=str(folder),
                gt_dir="",
                eval_dir="",
                realesrgan_model_path="dummy.pth",
                scale_factor=2,
                save_overwrite=True,
            )
            worker = self.esrgan_gui.SuperResolutionWorker(cfg, queue.Queue(), threading.Event())
            with patch.object(
                worker, "_init_models", return_value=(_FakeUpsampler(200, scale=2), None)
            ):
                worker.run()

            kept = cv2.imread(str(original))
            self.assertEqual(kept.shape[:2], (8, 8))
            self.assertEqual(int(kept[0, 0, 0]), 25)
            self.assertEqual([Path(p).name for p in worker.processed_paths], ["scan_sr.png"])

    def test_overwrite_mode_never_replaces_the_ground_truth_originals(self):
        with TemporaryDirectory() as tmp:
            lr_dir, hr_dir = Path(tmp) / "LR", Path(tmp) / "HR"
            lr_dir.mkdir()
            hr_dir.mkdir()
            truth = hr_dir / "scan.png"
            self.assertTrue(
                cv2.imwrite(str(lr_dir / "scan.png"), np.full((8, 8, 3), 25, dtype=np.uint8))
            )
            self.assertTrue(cv2.imwrite(str(truth), np.full((16, 16, 3), 99, dtype=np.uint8)))
            cfg = self.esrgan_gui.SRConfig(
                lr_dir=str(lr_dir),
                sr_dir=str(hr_dir),
                gt_dir=str(hr_dir),
                eval_dir="",
                realesrgan_model_path="dummy.pth",
                scale_factor=2,
                save_overwrite=True,
            )
            worker = self.esrgan_gui.SuperResolutionWorker(cfg, queue.Queue(), threading.Event())
            with patch.object(
                worker, "_init_models", return_value=(_FakeUpsampler(200, scale=2), None)
            ):
                worker.run()

            self.assertEqual(int(cv2.imread(str(truth))[0, 0, 0]), 99)
            self.assertEqual([Path(p).name for p in worker.processed_paths], ["scan_sr.png"])
            # Compared with the real ground truth, not with the result itself.
            self.assertLess(worker.metrics[0].psnr_gt, 20)

    def test_shared_gt_preview_tracks_the_actual_numbered_output(self):
        with TemporaryDirectory() as tmp:
            lr, hr = Path(tmp) / "LR", Path(tmp) / "HR"
            lr.mkdir()
            hr.mkdir()
            image = lr / "scan.png"
            truth = hr / "scan.png"
            for path, value in [(image, 25), (truth, 99), (hr / "scan_sr.png", 125)]:
                self.assertTrue(cv2.imwrite(str(path), np.full((16, 16, 3), value, np.uint8)))
            cfg = self.esrgan_gui.SRConfig(
                lr_dir=str(lr), gt_dir=str(hr), sr_dir=str(hr),
                realesrgan_model_path="dummy.pth", scale_factor=2, save_overwrite=True,
            )
            worker = self.esrgan_gui.SuperResolutionWorker(cfg, queue.Queue(), threading.Event())
            with patch.object(worker, "_init_models", return_value=(_FakeUpsampler(200), None)):
                worker.run()
            previews = {}
            ui = types.SimpleNamespace(
                worker=worker, image_paths=[str(image)],
                listbox=types.SimpleNamespace(curselection=lambda: [0]),
                var_sr_dir=types.SimpleNamespace(get=lambda: str(hr)),
                var_gt_dir=types.SimpleNamespace(get=lambda: str(hr)),
                lbl_lr=None, lbl_sr=None, lbl_gt=None,
                _set_preview=lambda label, path, which: previews.update({which: Path(path)}),
            )
            with patch.object(self.esrgan_gui, "PIL_OK", True):
                self.esrgan_gui.ESRGANApp._on_select_image(ui)
            self.assertEqual(previews["gt"], truth)
            self.assertEqual(previews["sr"], hr / "scan_sr_1.png")
            self.assertEqual(int(cv2.imread(str(previews["sr"]))[0, 0, 0]), 200)

    def test_shared_hr_folder_does_not_create_a_false_exact_gt(self):
        with TemporaryDirectory() as tmp:
            lr, hr = Path(tmp) / "LR", Path(tmp) / "HR"
            lr.mkdir()
            hr.mkdir()
            source = lr / "0801x4.png"
            truth = hr / "0801.png"
            self.assertTrue(cv2.imwrite(str(source), np.full((8, 8, 3), 25, np.uint8)))
            self.assertTrue(cv2.imwrite(str(truth), np.full((16, 16, 3), 99, np.uint8)))
            cfg = self.esrgan_gui.SRConfig(
                lr_dir=str(lr), gt_dir=str(hr), sr_dir=str(hr),
                realesrgan_model_path="dummy.pth", scale_factor=2, save_overwrite=True,
            )
            for _ in range(2):
                worker = self.esrgan_gui.SuperResolutionWorker(cfg, queue.Queue(), threading.Event())
                with patch.object(worker, "_init_models", return_value=(_FakeUpsampler(200), None)):
                    worker.run()
                self.assertLess(worker.metrics[0].psnr_gt, 20)
                self.assertEqual(Path(self.esrgan_gui.resolve_gt_path(str(hr), str(source))), truth)

    def test_validate_refuses_identical_input_and_output_folder(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "photos"
            folder.mkdir()
            weights = Path(tmp) / "model.pth"
            weights.write_bytes(b"stub")
            values = {
                "root": tmp, "lr_dir": str(folder), "sr_dir": str(folder) + os.sep,
                "gt_dir": "", "eval_dir": "", "model_path": str(weights), "scale": 4,
                "tile": 0, "tile_pad": 10, "pre_pad": 0, "half": False, "face": False,
                "gfpgan_path": "", "overwrite": True,
            }

            def _app(**changes):
                merged = {**values, **changes}
                return types.SimpleNamespace(**{
                    f"var_{key}": types.SimpleNamespace(get=lambda v=val: v)
                    for key, val in merged.items()
                })

            with patch.object(self.esrgan_gui, "ESRGAN_OK", True), patch.object(
                self.esrgan_gui, "messagebox"
            ) as box:
                validate = self.esrgan_gui.ESRGANApp._validate
                self.assertIsNone(validate(_app()))
                box.showwarning.assert_called_once()
                self.assertIsNotNone(validate(_app(sr_dir=str(Path(tmp) / "SR"))))
                # Without overwriting, results get an _sr suffix, so sharing a folder is fine.
                self.assertIsNotNone(validate(_app(overwrite=False)))

    def test_div2k_gt_matching_repo_files_and_priority(self):
        resolve_gt_path = self.esrgan_gui.resolve_gt_path
        repo_lr = REPO_ROOT / "LR" / "0801x4.png"
        repo_hr = REPO_ROOT / "HR" / "0801.png"
        self.assertTrue(repo_lr.is_file(), f"Expected repo LR file {repo_lr}")
        self.assertTrue(repo_hr.is_file(), f"Expected repo HR file {repo_hr}")

        resolved = resolve_gt_path(str(REPO_ROOT / "HR"), str(repo_lr))
        self.assertIsNotNone(resolved)
        self.assertEqual(Path(resolved).resolve(), repo_hr.resolve())

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lr_dir = tmp_path / "LR"
            sr_dir = tmp_path / "SR"
            hr_dir = tmp_path / "HR"
            lr_dir.mkdir()
            sr_dir.mkdir()
            hr_dir.mkdir()

            hr_img = np.zeros((16, 16, 3), dtype=np.uint8)
            hr_img[:, :8] = 60
            hr_img[:, 8:] = 200
            lr_img = cv2.resize(hr_img, (4, 4), interpolation=cv2.INTER_AREA)

            self.assertTrue(cv2.imwrite(str(lr_dir / "0801x4.png"), lr_img))
            self.assertTrue(cv2.imwrite(str(hr_dir / "0801.png"), hr_img))

            # Suffix variants & extension fallback
            self.assertTrue(cv2.imwrite(str(hr_dir / "0802.jpg"), hr_img))
            self.assertEqual(
                Path(resolve_gt_path(str(hr_dir), "0802_bicubic_x4.png")).name,
                "0802.jpg",
            )
            self.assertTrue(cv2.imwrite(str(hr_dir / "0803.webp"), hr_img))
            self.assertEqual(
                Path(resolve_gt_path(str(hr_dir), "0803-x2.png")).name,
                "0803.webp",
            )
            self.assertTrue(cv2.imwrite(str(hr_dir / "0804.tif"), hr_img))
            self.assertEqual(
                Path(resolve_gt_path(str(hr_dir), "0804_LR.PNG")).name,
                "0804.tif",
            )

            # Words ending in 'lr' without separator (e.g. dslr.png) must NOT falsely match ds.png
            self.assertTrue(cv2.imwrite(str(hr_dir / "ds.png"), hr_img))
            self.assertIsNone(resolve_gt_path(str(hr_dir), "dslr.png"))

            # Exact basename match takes strict priority over stripped stem
            self.assertTrue(cv2.imwrite(str(hr_dir / "0805x4.png"), hr_img))
            self.assertTrue(cv2.imwrite(str(hr_dir / "0805.png"), hr_img))
            self.assertEqual(
                Path(resolve_gt_path(str(hr_dir), "0805x4.png")).name,
                "0805x4.png",
            )

            # End-to-end SuperResolutionWorker computes PSNR & SSIM for 0801x4.png -> 0801.png
            cfg = self.esrgan_gui.SRConfig(
                lr_dir=str(lr_dir),
                sr_dir=str(sr_dir),
                gt_dir=str(hr_dir),
                eval_dir="",
                realesrgan_model_path="dummy.pth",
                scale_factor=4,
                save_overwrite=True,
            )
            msg_q = queue.Queue()
            stop_event = threading.Event()
            worker = self.esrgan_gui.SuperResolutionWorker(cfg, msg_q, stop_event)

            class _PerfectUpsampler:
                def enhance(self, _img, outscale=4):
                    return hr_img.copy(), None

            with patch.object(worker, "_init_models", return_value=(_PerfectUpsampler(), None)):
                worker.run()

            self.assertEqual(len(worker.metrics), 1)
            m = worker.metrics[0]
            self.assertEqual(m.filename, "0801x4.png")
            self.assertIsNotNone(m.psnr_gt)
            self.assertIsNotNone(m.ssim_gt)
            self.assertGreaterEqual(m.psnr_gt, 90.0)
            self.assertGreater(m.ssim_gt, 0.999)

            # Verify GUI single-image selection preview also resolves DIV2K HR/0801.png
            preview_calls = {}
            dummy_app = types.SimpleNamespace(
                image_paths=[str(lr_dir / "0801x4.png")],
                listbox=types.SimpleNamespace(curselection=lambda: (0,)),
                var_sr_dir=types.SimpleNamespace(get=lambda: str(sr_dir)),
                var_gt_dir=types.SimpleNamespace(get=lambda: str(hr_dir)),
                lbl_lr="lr_lbl",
                lbl_sr="sr_lbl",
                lbl_gt="gt_lbl",
                _set_preview=lambda _lbl, path, which: preview_calls.__setitem__(which, path),
            )
            with patch.object(self.esrgan_gui, "PIL_OK", True):
                self.esrgan_gui.ESRGANApp._on_select_image(dummy_app)
            self.assertEqual(
                Path(preview_calls["gt"]).resolve(),
                (hr_dir / "0801.png").resolve(),
            )

    def test_frequency_bands_non_overlapping_and_recovery_rate_accurate(self):
        for label, mod in [("cn", self.cn_eval), ("en", self.en_eval)]:
            with self.subTest(script=label):
                for shape in [(128, 128), (64, 96), (339, 510), (8, 8)]:
                    low_m, mid_m, high_m = mod.compute_frequency_band_masks(shape)
                    self.assertEqual(low_m.shape, shape)
                    self.assertFalse(bool(np.any(low_m & mid_m)))
                    self.assertFalse(bool(np.any(low_m & high_m)))
                    self.assertFalse(bool(np.any(mid_m & high_m)))
                    self.assertTrue(bool(np.all(low_m | mid_m | high_m)))
                    self.assertEqual(
                        int(low_m.sum() + mid_m.sum() + high_m.sum()),
                        shape[0] * shape[1],
                    )
                    self.assertGreater(int(low_m.sum()), 0)
                    self.assertGreater(int(mid_m.sum()), 0)
                    self.assertGreater(int(high_m.sum()), 0)

                evaluator = mod.QuantitativeEvaluator(device="cpu")
                with TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    h, w = 128, 128
                    y, x = np.mgrid[:h, :w]

                    # Pure low-freq constant vs pure high-freq checkerboard
                    low_img = np.full((h, w), 128, dtype=np.uint8)
                    bright_low_img = np.full((h, w), 220, dtype=np.uint8)
                    checker_img = (((y + x) % 2) * 255).astype(np.uint8)

                    # Also band-limited mid-freq vs high-freq textures via inverse FFT
                    low_m, mid_m, high_m = mod.compute_frequency_band_masks((h, w))
                    rng = np.random.default_rng(123)
                    base_fft = np.fft.fftshift(np.fft.fft2(rng.standard_normal((h, w))))

                    def _synth_band(mask: np.ndarray) -> np.ndarray:
                        spec = np.zeros_like(base_fft)
                        spec[mask] = base_fft[mask]
                        spatial = np.real(np.fft.ifft2(np.fft.ifftshift(spec)))
                        spatial = spatial / (np.std(spatial) + 1e-8) * 35.0 + 128.0
                        return np.clip(np.rint(spatial), 0, 255).astype(np.uint8)

                    mid_band_img = _synth_band(mid_m)
                    high_band_img = _synth_band(high_m)

                    p_low = tmp_path / "pure_low.png"
                    p_bright_low = tmp_path / "bright_low.png"
                    p_checker = tmp_path / "checker.png"
                    p_mid = tmp_path / "mid_band.png"
                    p_high = tmp_path / "high_band.png"
                    cv2.imwrite(str(p_low), low_img)
                    cv2.imwrite(str(p_bright_low), bright_low_img)
                    cv2.imwrite(str(p_checker), checker_img)
                    cv2.imwrite(str(p_mid), mid_band_img)
                    cv2.imwrite(str(p_high), high_band_img)

                    f_low = evaluator.frequency_analysis(str(p_low))
                    f_bright_low = evaluator.frequency_analysis(str(p_bright_low))
                    f_checker = evaluator.frequency_analysis(str(p_checker))
                    f_mid = evaluator.frequency_analysis(str(p_mid))
                    f_high = evaluator.frequency_analysis(str(p_high))

                    # Pure low-freq image has zero mid & high energy, and low != mid
                    self.assertGreater(f_low["low_freq_energy"], 0.0)
                    self.assertEqual(f_low["mid_freq_energy"], 0.0)
                    self.assertEqual(f_low["high_freq_energy"], 0.0)
                    self.assertNotEqual(f_low["low_freq_energy"], f_low["mid_freq_energy"])

                    # Checkerboard has strictly positive high-freq energy and zero mid energy
                    self.assertEqual(f_checker["mid_freq_energy"], 0.0)
                    self.assertGreater(f_checker["high_freq_energy"], f_low["high_freq_energy"])

                    # Mid-band and high-band images peak in their respective bands
                    self.assertGreater(f_mid["mid_freq_energy"], f_mid["low_freq_energy"])
                    self.assertGreater(f_mid["mid_freq_energy"], f_mid["high_freq_energy"])
                    self.assertGreater(f_high["high_freq_energy"], f_high["low_freq_energy"])
                    self.assertGreater(f_high["high_freq_energy"], f_high["mid_freq_energy"])

                    # Verify report recovery rate is NOT fooled by pure DC/low-freq change (must be 0.00%)
                    out_zero = tmp_path / "out_zero"
                    out_zero.mkdir()
                    synthetic_zero_recovery = [{
                        "image_name": "0801.png",
                        "psnr": 25.0,
                        "ssim": 0.8,
                        "lpips": 0.1,
                        "freq_analysis": {
                            "lr": f_low,
                            "sr": f_bright_low,
                            "hr": f_checker,
                        },
                    }]
                    evaluator.generate_report(synthetic_zero_recovery, 10.0, str(out_zero), [], str(tmp_path))
                    report_zero = (out_zero / "evaluation_report.txt").read_text(encoding="utf-8")
                    if label == "cn":
                        self.assertIn("高频恢复率: 0.00%", report_zero)
                    else:
                        self.assertIn("High-frequency recovery rate: 0.00%", report_zero)

                    # Verify 100% recovery when SR matches HR checkerboard high-frequency energy
                    out_full = tmp_path / "out_full"
                    out_full.mkdir()
                    synthetic_full_recovery = [{
                        "image_name": "0801.png",
                        "psnr": 99.0,
                        "ssim": 1.0,
                        "lpips": 0.0,
                        "freq_analysis": {
                            "lr": f_low,
                            "sr": f_checker,
                            "hr": f_checker,
                        },
                    }]
                    evaluator.generate_report(synthetic_full_recovery, 1.0, str(out_full), [], str(tmp_path))
                    report_full = (out_full / "evaluation_report.txt").read_text(encoding="utf-8")
                    if label == "cn":
                        self.assertIn("高频恢复率: 100.00%", report_full)
                    else:
                        self.assertIn("High-frequency recovery rate: 100.00%", report_full)

    def test_evaluation_over_seven_pairs_retains_at_most_three_spectrums(self):
        for label, mod in [("cn", self.cn_eval), ("en", self.en_eval)]:
            with self.subTest(script=label):
                with TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    lr_dir = tmp_path / "LR"
                    hr_dir = tmp_path / "HR"
                    sr_dir = tmp_path / "SR"
                    out_dir = tmp_path / "output"
                    lr_dir.mkdir()
                    hr_dir.mkdir()
                    sr_dir.mkdir()

                    h, w = 64, 64
                    y, x = np.mgrid[:h, :w]
                    num_pairs = 7  # > 5 pairs as required

                    for idx in range(1, num_pairs + 1):
                        stem = f"080{idx}"
                        hr_img = (((y + x + idx) % 2) * 180 + 30).astype(np.uint8)
                        hr_bgr = cv2.cvtColor(hr_img, cv2.COLOR_GRAY2BGR)
                        lr_bgr = cv2.GaussianBlur(hr_bgr, (9, 9), 2.5)
                        lr_small = cv2.resize(lr_bgr, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
                        sr_bgr = cv2.addWeighted(lr_bgr, 0.4, hr_bgr, 0.6, 0.0)

                        self.assertTrue(cv2.imwrite(str(hr_dir / f"{stem}.png"), hr_bgr))
                        self.assertTrue(cv2.imwrite(str(lr_dir / f"{stem}x4.png"), lr_small))
                        self.assertTrue(cv2.imwrite(str(sr_dir / f"{stem}x4.png"), sr_bgr))

                    evaluator = mod.QuantitativeEvaluator(device="cpu")
                    captured_freq_results = []
                    orig_plot = evaluator.plot_frequency_comparison

                    def _spy_plot(frequency_results, output_dir, lr_directory):
                        captured_freq_results.extend(frequency_results)
                        return orig_plot(frequency_results, output_dir, lr_directory)

                    with patch.object(evaluator, "calculate_fid", return_value=15.25), patch.object(
                        evaluator, "plot_frequency_comparison", side_effect=_spy_plot
                    ):
                        results, fid_value = evaluator.comprehensive_evaluation(
                            str(lr_dir), str(hr_dir), str(sr_dir), str(out_dir)
                        )

                    self.assertEqual(len(results), num_pairs)
                    self.assertAlmostEqual(fid_value, 15.25)

                    # At most 3 sample items in frequency_results AND in results hold 2D spectrum arrays
                    self.assertLessEqual(len(captured_freq_results), 3)
                    self.assertEqual(len(captured_freq_results), 3)

                    items_with_spectrum = sum(
                        1
                        for r in results
                        if any(
                            r["freq_analysis"][band]["spectrum"] is not None
                            for band in ("hr", "sr", "lr")
                        )
                    )
                    self.assertLessEqual(items_with_spectrum, 3)

                    # Scalar metrics and all expected dict keys exist for every single pair
                    for r in results:
                        self.assertGreater(r["psnr"], 0.0)
                        for band in ("hr", "sr", "lr"):
                            fa = r["freq_analysis"][band]
                            for key in ("low_freq_energy", "mid_freq_energy", "high_freq_energy", "spectrum"):
                                self.assertIn(key, fa)

                    # Verify report & both plots succeeded on disk
                    report_file = out_dir / "evaluation_report.txt"
                    freq_plot = out_dir / "frequency_comparison.png"
                    dist_plot = out_dir / "metrics_distribution.png"
                    self.assertTrue(report_file.is_file() and report_file.stat().st_size > 0)
                    self.assertTrue(freq_plot.is_file() and freq_plot.stat().st_size > 0)
                    self.assertTrue(dist_plot.is_file() and dist_plot.stat().st_size > 0)

                    report_content = report_file.read_text(encoding="utf-8")
                    rate_match = re.search(
                        r"(?:高频恢复率|High-frequency recovery rate):\s*([+-]?\d+\.\d+)%",
                        report_content,
                    )
                    self.assertIsNotNone(rate_match, report_content)


if __name__ == "__main__":
    unittest.main()
