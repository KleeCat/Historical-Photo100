import importlib
import json
import os
import subprocess
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

import paper_compare_single_case
from paper_compare_single_case import (
    MODEL_SPECS,
    align_to_reference,
    bicubic_upscale_to_size,
    build_method_result,
    build_model_file_map,
    build_output_file_map,
    clip_focus_box,
    compute_psnr_ssim,
    center_crop_to_match,
    draw_focus_boxes,
    extract_focus_crop,
    fit_image_into_box,
    format_figure_title,
    format_metric_lines,
    generate_single_case_comparison,
    get_default_focus_boxes,
    load_case_metadata,
    load_esrgan_model,
    load_image_bgr,
    make_input_display_image,
    normalize_esrgan_state_dict_keys,
    render_comparison_figure,
    resolve_device,
    save_image_bgr,
    unwrap_checkpoint_state_dict,
    validate_inputs,
    write_metrics_files,
)


class TestPaperCompareSingleCase(unittest.TestCase):
    @staticmethod
    def _fake_structural_similarity(reference_gray, image_gray, data_range=255):
        diff = np.abs(reference_gray.astype(np.float32) - image_gray.astype(np.float32))
        normalized_error = float(np.mean(diff) / max(float(data_range), 1.0))
        return max(0.0, 1.0 - normalized_error)

    def test_module_import_survives_torch_runtime_load_failure(self):
        with TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            torch_pkg = tmp_path / "torch"
            torch_pkg.mkdir()
            (torch_pkg / "__init__.py").write_text(
                "raise OSError('simulated torch DLL load failure')\n",
                encoding="utf-8",
            )

            env = os.environ.copy()
            pythonpath_entries = [
                str(tmp_path),
                str(Path(__file__).resolve().parents[1]),
            ]
            existing_pythonpath = env.get("PYTHONPATH")
            if existing_pythonpath:
                pythonpath_entries.append(existing_pythonpath)
            env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import paper_compare_single_case as m; "
                        "print(m.format_figure_title('Bicubic x4'))"
                    ),
                ],
                capture_output=True,
                text=True,
                env=env,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Bicubic ×4", result.stdout)

    def test_bicubic_upscale_to_size_matches_target_shape(self):
        img = np.zeros((4, 5, 3), dtype=np.uint8)
        out = bicubic_upscale_to_size(img, (17, 19))
        self.assertEqual(out.shape, (17, 19, 3))

    def test_center_crop_to_match_returns_hr_shape(self):
        img = np.zeros((12, 14, 3), dtype=np.uint8)
        out = center_crop_to_match(img, (8, 10))
        self.assertEqual(out.shape, (8, 10, 3))

    def test_format_metric_lines_formats_psnr_and_ssim(self):
        self.assertEqual(
            format_metric_lines(28.95, 0.8923),
            [
                "PSNR: 28.95 dB",
                "SSIM: 0.8923",
            ],
        )

    def test_format_figure_title_uses_multiplication_sign(self):
        self.assertEqual(format_figure_title("Bicubic x4"), "Bicubic ×4")
        self.assertEqual(format_figure_title("Real-ESRGAN x4"), "Real-ESRGAN ×4")
        self.assertEqual(format_figure_title("Input"), "Input")

    def test_validate_inputs_accepts_existing_lr_hr_pair(self):
        with TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            lr_path = tmp_path / "sample_lr.png"
            hr_path = tmp_path / "sample_hr.png"
            lr_path.write_bytes(b"lr")
            hr_path.write_bytes(b"hr")

            lr_result, hr_result = validate_inputs(lr_path, hr_path)

            self.assertEqual(lr_result, lr_path.resolve())
            self.assertEqual(hr_result, hr_path.resolve())

    def test_compute_psnr_ssim_returns_two_numeric_fields(self):
        hr = np.full((12, 12, 3), 128, dtype=np.uint8)
        sr = hr.copy()
        sr[0, 0] = 120

        with patch(
            "paper_compare_single_case._structural_similarity",
            side_effect=self._fake_structural_similarity,
        ):
            result = compute_psnr_ssim(sr, hr)

        self.assertIn("psnr", result)
        self.assertIn("ssim", result)
        self.assertIsInstance(result["psnr"], float)
        self.assertIsInstance(result["ssim"], float)

    def test_build_method_result_returns_unified_structure(self):
        hr = np.full((10, 10, 3), 128, dtype=np.uint8)
        sr = hr.copy()
        sr[0, 0] = 120

        with patch(
            "paper_compare_single_case._structural_similarity",
            side_effect=self._fake_structural_similarity,
        ):
            result = build_method_result("Bicubic", sr, hr)

        self.assertEqual(result["name"], "Bicubic")
        self.assertEqual(result["image"].shape, sr.shape)
        self.assertIn("psnr", result)
        self.assertIn("ssim", result)

    def test_align_to_reference_center_crops_larger_image(self):
        hr = np.zeros((12, 12, 3), dtype=np.uint8)
        sr = np.zeros((14, 14, 3), dtype=np.uint8)

        result = align_to_reference(sr, hr)

        self.assertEqual(result.shape, hr.shape)

    def test_build_output_file_map_returns_expected_filenames(self):
        output_map = build_output_file_map(Path("D:/demo/output"))

        self.assertEqual(output_map["input"].name, "input.png")
        self.assertEqual(output_map["bicubic"].name, "bicubic_x4.png")
        self.assertEqual(output_map["srcnn"].name, "srcnn_x4.png")
        self.assertEqual(output_map["esrgan"].name, "esrgan_x4.png")
        self.assertEqual(output_map["realesrgan"].name, "realesrgan_x4.png")
        self.assertEqual(output_map["metrics_json"].name, "metrics.json")
        self.assertEqual(output_map["metrics_txt"].name, "metrics.txt")
        self.assertEqual(output_map["comparison"].name, "comparison_with_metrics.png")

    def test_write_metrics_files_serializes_infinite_psnr_as_null(self):
        with TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            output_map = build_output_file_map(tmp_path)
            image = np.zeros((16, 16, 3), dtype=np.uint8)
            with patch(
                "paper_compare_single_case._structural_similarity",
                side_effect=self._fake_structural_similarity,
            ):
                perfect_result = build_method_result("Perfect", image, image)

            write_metrics_files(
                lr_path=tmp_path / "lr.png",
                hr_path=tmp_path / "hr.png",
                method_results=[perfect_result],
                output_file_map=output_map,
            )

            payload = json.loads(output_map["metrics_json"].read_text(encoding="utf-8"))
            self.assertIsNone(payload["methods"][0]["psnr"])
            self.assertEqual(payload["methods"][0]["ssim"], 1.0)

    def test_load_case_metadata_reads_project_case_config(self):
        with TemporaryDirectory() as tmp_dir:
            project_root = Path(tmp_dir)
            metadata_dir = project_root / "paper_compare_cases" / "0844"
            metadata_dir.mkdir(parents=True)
            metadata_path = metadata_dir / "meta.json"
            metadata_path.write_text(
                json.dumps(
                    {
                        "paper_compare_focus_boxes": [
                            [0.22, 0.52, 0.16, 0.12],
                            [0.40, 0.68, 0.16, 0.14],
                            [0.69, 0.18, 0.16, 0.16],
                        ]
                    }
                ),
                encoding="utf-8",
            )

            metadata = load_case_metadata(
                lr_path=project_root / "LR" / "0844x4.png",
                hr_path=project_root / "HR" / "0844.png",
                case_id="0844",
                project_root=project_root,
            )

            self.assertEqual(metadata["paper_compare_focus_boxes"][0], [0.22, 0.52, 0.16, 0.12])

    def test_get_default_focus_boxes_returns_regions_from_case_metadata(self):
        metadata = {
            "paper_compare_focus_boxes": [
                [0.22, 0.52, 0.16, 0.12],
                [0.40, 0.68, 0.16, 0.14],
                [0.69, 0.18, 0.16, 0.16],
            ]
        }
        focus_boxes = get_default_focus_boxes("0844", (1356, 2040, 3), case_metadata=metadata)

        self.assertEqual(len(focus_boxes), 3)
        for focus_box in focus_boxes:
            x, y, width, height = focus_box
            self.assertGreater(width, 0)
            self.assertGreater(height, 0)
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)

    def test_make_input_display_image_matches_reference_shape(self):
        lr = np.zeros((4, 5, 3), dtype=np.uint8)
        hr = np.zeros((16, 20, 3), dtype=np.uint8)

        display = make_input_display_image(lr, hr)

        self.assertEqual(display.shape, hr.shape)

    def test_normalize_esrgan_state_dict_keys_maps_old_basicsr_names(self):
        old_state = {
            "model.0.weight": "conv_first",
            "model.1.sub.0.RDB1.conv1.0.weight": "rdb_conv",
            "model.1.sub.23.weight": "trunk_conv",
            "model.3.weight": "upconv1",
            "model.6.weight": "upconv2",
            "model.8.weight": "hrconv",
            "model.10.weight": "conv_last",
        }

        normalized = normalize_esrgan_state_dict_keys(old_state)

        self.assertEqual(normalized["conv_first.weight"], "conv_first")
        self.assertEqual(
            normalized["RRDB_trunk.0.RDB1.conv1.weight"],
            "rdb_conv",
        )
        self.assertEqual(normalized["trunk_conv.weight"], "trunk_conv")
        self.assertEqual(normalized["upconv1.weight"], "upconv1")
        self.assertEqual(normalized["upconv2.weight"], "upconv2")
        self.assertEqual(normalized["HRconv.weight"], "hrconv")
        self.assertEqual(normalized["conv_last.weight"], "conv_last")

    def test_fit_image_into_box_returns_fixed_shape_for_portrait_and_landscape(self):
        portrait = np.zeros((20, 10, 3), dtype=np.uint8)
        landscape = np.zeros((10, 20, 3), dtype=np.uint8)

        portrait_box = fit_image_into_box(portrait, (12, 12))
        landscape_box = fit_image_into_box(landscape, (12, 12))

        self.assertEqual(portrait_box.shape, (12, 12, 3))
        self.assertEqual(landscape_box.shape, (12, 12, 3))
        self.assertTrue(np.all(portrait_box[0, 0] == 255))
        self.assertTrue(np.all(landscape_box[0, 0] == 255))

    def test_clip_focus_box_clamps_to_image_bounds(self):
        clipped = clip_focus_box((8, 7, 10, 10), (12, 14, 3))

        self.assertEqual(clipped, (8, 7, 6, 5))

    def test_extract_focus_crop_returns_expected_region(self):
        image = np.arange(12 * 10 * 3, dtype=np.uint8).reshape(10, 12, 3)

        crop = extract_focus_crop(image, (2, 3, 4, 5))

        self.assertEqual(crop.shape, (5, 4, 3))
        np.testing.assert_array_equal(crop[0, 0], image[3, 2])
        np.testing.assert_array_equal(crop[-1, -1], image[7, 5])

    def test_draw_focus_boxes_paints_red_borders(self):
        image = np.zeros((30, 30, 3), dtype=np.uint8)

        outlined = draw_focus_boxes(image, [(5, 6, 10, 8)], thickness=1)

        np.testing.assert_array_equal(outlined[6, 5], np.array([0, 0, 255], dtype=np.uint8))
        np.testing.assert_array_equal(outlined[13, 14], np.array([0, 0, 255], dtype=np.uint8))

    def test_render_comparison_figure_outputs_multi_row_layout_without_metrics_text(self):
        input_display = np.full((80, 60, 3), 180, dtype=np.uint8)
        method_results = [
            {
                "name": "Bicubic x4",
                "image": np.full((80, 60, 3), 120, dtype=np.uint8),
                "psnr": 30.0,
                "ssim": 0.9,
            },
            {
                "name": "SRCNN x4",
                "image": np.full((80, 60, 3), 100, dtype=np.uint8),
                "psnr": 31.0,
                "ssim": 0.91,
            },
            {
                "name": "ESRGAN x4",
                "image": np.full((80, 60, 3), 90, dtype=np.uint8),
                "psnr": 29.0,
                "ssim": 0.88,
            },
            {
                "name": "Real-ESRGAN x4",
                "image": np.full((80, 60, 3), 80, dtype=np.uint8),
                "psnr": 30.5,
                "ssim": 0.89,
            },
        ]
        focus_boxes = [
            (8, 8, 12, 12),
            (20, 18, 14, 14),
            (16, 42, 18, 16),
        ]

        with TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "comparison.png"

            with patch(
                "paper_compare_single_case.format_metric_lines",
                side_effect=AssertionError("render should not call metric formatter"),
            ):
                render_comparison_figure(
                    input_display_bgr=input_display,
                    method_results=method_results,
                    output_path=output_path,
                    display_max_height=80,
                    focus_boxes=focus_boxes,
                )

            rendered = load_image_bgr(output_path)
            self.assertIsNotNone(rendered)
            self.assertGreater(rendered.shape[0], 500)
            self.assertGreater(rendered.shape[1], 1200)

    def test_render_comparison_figure_only_draws_focus_boxes_on_input_column(self):
        input_display = np.full((80, 60, 3), 180, dtype=np.uint8)
        method_results = [
            {
                "name": "Bicubic x4",
                "image": np.full((80, 60, 3), 120, dtype=np.uint8),
                "psnr": 30.0,
                "ssim": 0.9,
            },
            {
                "name": "SRCNN x4",
                "image": np.full((80, 60, 3), 100, dtype=np.uint8),
                "psnr": 31.0,
                "ssim": 0.91,
            },
            {
                "name": "ESRGAN x4",
                "image": np.full((80, 60, 3), 90, dtype=np.uint8),
                "psnr": 29.0,
                "ssim": 0.88,
            },
            {
                "name": "Real-ESRGAN x4",
                "image": np.full((80, 60, 3), 80, dtype=np.uint8),
                "psnr": 30.5,
                "ssim": 0.89,
            },
        ]
        focus_boxes = [
            (8, 8, 12, 12),
            (20, 18, 14, 14),
            (16, 42, 18, 16),
        ]

        with TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "comparison.png"

            with patch(
                "paper_compare_single_case.draw_focus_boxes",
                side_effect=lambda image, *args, **kwargs: image,
            ) as draw_boxes:
                render_comparison_figure(
                    input_display_bgr=input_display,
                    method_results=method_results,
                    output_path=output_path,
                    display_max_height=80,
                    focus_boxes=focus_boxes,
                )

            self.assertEqual(draw_boxes.call_count, 1)

    @staticmethod
    def _build_minimal_torch_stub():
        """Create a lightweight numpy-backed torch/nn/F stub for RRDBNet_arch tests."""

        class _StubTensor:
            def __init__(self, array: np.ndarray):
                self._array = np.asarray(array, dtype=np.float32)

            @property
            def shape(self) -> tuple[int, ...]:
                return self._array.shape

            @property
            def dtype(self):
                return self._array.dtype

            def numpy(self) -> np.ndarray:
                return self._array

            def copy_from(self, other: "_StubTensor | np.ndarray") -> None:
                other_arr = other._array if isinstance(other, _StubTensor) else np.asarray(other, dtype=np.float32)
                if other_arr.shape != self._array.shape:
                    raise RuntimeError(f"Shape mismatch: expected {self._array.shape}, got {other_arr.shape}")
                self._array = other_arr.copy()

            def clone(self) -> "_StubTensor":
                return _StubTensor(self._array.copy())

            def detach(self) -> "_StubTensor":
                return self

            def cpu(self) -> "_StubTensor":
                return self

            def float(self) -> "_StubTensor":
                return _StubTensor(self._array.astype(np.float32, copy=False))

            def to(self, _device) -> "_StubTensor":
                return self

            def unsqueeze(self, dim: int) -> "_StubTensor":
                return _StubTensor(np.expand_dims(self._array, axis=dim))

            def squeeze(self, dim: int | None = None) -> "_StubTensor":
                if dim is None:
                    return _StubTensor(np.squeeze(self._array))
                return _StubTensor(np.squeeze(self._array, axis=dim))

            def clamp(self, min_val: float, max_val: float) -> "_StubTensor":
                return _StubTensor(np.clip(self._array, min_val, max_val))

            def __mul__(self, scalar: float) -> "_StubTensor":
                return _StubTensor(self._array * np.float32(scalar))

            def __rmul__(self, scalar: float) -> "_StubTensor":
                return self.__mul__(scalar)

            def __add__(self, other: "_StubTensor") -> "_StubTensor":
                return _StubTensor(self._array + other._array)

        class _Module:
            def __init__(self) -> None:
                object.__setattr__(self, "_modules", {})
                object.__setattr__(self, "_parameters", {})
                object.__setattr__(self, "training", True)

            def __setattr__(self, name: str, value) -> None:
                if isinstance(value, _Module):
                    self._modules[name] = value
                elif isinstance(value, _StubTensor):
                    self._parameters[name] = value
                object.__setattr__(self, name, value)

            def __call__(self, *args, **kwargs):
                return self.forward(*args, **kwargs)

            def to(self, _device):
                return self

            def eval(self):
                object.__setattr__(self, "training", False)
                for child in self._modules.values():
                    child.eval()
                return self

            def state_dict(self, prefix: str = "") -> dict[str, _StubTensor]:
                out: dict[str, _StubTensor] = {}
                for name, param in self._parameters.items():
                    out[f"{prefix}{name}"] = param.clone()
                for name, module in self._modules.items():
                    out.update(module.state_dict(prefix=f"{prefix}{name}."))
                return out

            def _all_parameter_refs(self, prefix: str = "") -> dict[str, _StubTensor]:
                out: dict[str, _StubTensor] = {}
                for name, param in self._parameters.items():
                    out[f"{prefix}{name}"] = param
                for name, module in self._modules.items():
                    out.update(module._all_parameter_refs(prefix=f"{prefix}{name}."))
                return out

            def load_state_dict(self, state_dict: dict[str, _StubTensor], strict: bool = True):
                param_refs = self._all_parameter_refs()
                missing_keys = [key for key in param_refs if key not in state_dict]
                unexpected_keys = [key for key in state_dict if key not in param_refs]
                if strict and (missing_keys or unexpected_keys):
                    raise RuntimeError(
                        f"Error(s) in loading state_dict: missing={missing_keys[:5]}, "
                        f"unexpected={unexpected_keys[:5]}"
                    )
                for key, param in param_refs.items():
                    if key in state_dict:
                        param.copy_from(state_dict[key])
                return missing_keys, unexpected_keys

        class _Sequential(_Module):
            def __init__(self, *layers: _Module) -> None:
                super().__init__()
                for idx, layer in enumerate(layers):
                    self._modules[str(idx)] = layer

            def forward(self, x):
                out = x
                for layer in self._modules.values():
                    out = layer(out)
                return out

        class _Conv2d(_Module):
            def __init__(
                self,
                in_channels: int,
                out_channels: int,
                kernel_size: int,
                stride: int = 1,
                padding: int = 0,
                bias: bool = True,
            ) -> None:
                super().__init__()
                k = int(kernel_size)
                self.stride = int(stride)
                self.padding = int(padding)
                self.weight = _StubTensor(
                    np.zeros((out_channels, in_channels, k, k), dtype=np.float32)
                )
                if bias:
                    self.bias = _StubTensor(np.zeros((out_channels,), dtype=np.float32))
                else:
                    self.bias = None

            def forward(self, x: _StubTensor) -> _StubTensor:
                inp = x.numpy()
                weight = self.weight.numpy()
                batch, _in_c, height, width = inp.shape
                out_c, _w_in_c, kh, kw = weight.shape
                padded = (
                    np.pad(
                        inp,
                        ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                        mode="constant",
                    )
                    if self.padding > 0
                    else inp
                )
                out_h = (height + 2 * self.padding - kh) // self.stride + 1
                out_w = (width + 2 * self.padding - kw) // self.stride + 1
                out = np.zeros((batch, out_c, out_h, out_w), dtype=np.float32)
                for i in range(out_h):
                    top = i * self.stride
                    for j in range(out_w):
                        left = j * self.stride
                        patch = padded[:, :, top : top + kh, left : left + kw]
                        out[:, :, i, j] = np.tensordot(patch, weight, axes=([1, 2, 3], [1, 2, 3]))
                if self.bias is not None:
                    out += self.bias.numpy().reshape(1, out_c, 1, 1)
                return _StubTensor(out)

        class _LeakyReLU(_Module):
            def __init__(self, negative_slope: float = 0.01, inplace: bool = False) -> None:
                super().__init__()
                self.negative_slope = float(negative_slope)
                self.inplace = bool(inplace)

            def forward(self, x: _StubTensor) -> _StubTensor:
                arr = x.numpy()
                return _StubTensor(np.where(arr >= 0.0, arr, arr * np.float32(self.negative_slope)))

        class _NoGrad:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc, tb):
                return False

        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")
        functional_mod = types.ModuleType("torch.nn.functional")

        nn_mod.Module = _Module
        nn_mod.Sequential = _Sequential
        nn_mod.Conv2d = _Conv2d
        nn_mod.LeakyReLU = _LeakyReLU
        nn_mod.functional = functional_mod

        def _interpolate(x: _StubTensor, scale_factor: int = 2, mode: str = "nearest") -> _StubTensor:
            if mode != "nearest":
                raise ValueError(f"Unsupported mode in stub: {mode}")
            factor = int(scale_factor)
            arr = np.repeat(np.repeat(x.numpy(), factor, axis=2), factor, axis=3)
            return _StubTensor(arr)

        functional_mod.interpolate = _interpolate

        torch_mod.Tensor = _StubTensor
        torch_mod.nn = nn_mod
        torch_mod.cat = lambda tensors, dim=0: _StubTensor(
            np.concatenate([t.numpy() for t in tensors], axis=dim)
        )
        torch_mod.from_numpy = lambda arr: _StubTensor(np.asarray(arr))
        torch_mod.no_grad = _NoGrad
        torch_mod.device = lambda name: str(name)
        torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch_mod._checkpoint_registry = {}

        def _fake_load(path, map_location=None, weights_only=False):
            del map_location, weights_only
            key = str(Path(path).resolve())
            if key not in torch_mod._checkpoint_registry:
                raise FileNotFoundError(f"No stub checkpoint registered for {key}")
            return torch_mod._checkpoint_registry[key]

        torch_mod.load = _fake_load
        return torch_mod, nn_mod, functional_mod

    @contextmanager
    def _rrdbnet_test_env(self):
        """Provide RRDBNet_arch + torch (real if installed, scoped stub otherwise) with zero leaks."""
        saved_globals = (
            paper_compare_single_case._TORCH_MODULE,
            paper_compare_single_case._TORCH_NN_MODULE,
            paper_compare_single_case._TORCH_IMPORT_ATTEMPTED,
            paper_compare_single_case._TORCH_IMPORT_ERROR,
            paper_compare_single_case._ESRGANRRDBNet,
        )
        had_rrdbnet_mod = "RRDBNet_arch" in sys.modules
        prior_rrdbnet_mod = sys.modules.get("RRDBNet_arch")

        torch_mod, nn_mod, functional_mod = self._build_minimal_torch_stub()
        stub_modules = {
            "torch": torch_mod,
            "torch.nn": nn_mod,
            "torch.nn.functional": functional_mod,
        }
        try:
            with patch.dict(sys.modules, stub_modules):
                sys.modules.pop("RRDBNet_arch", None)
                rrdbnet_arch = importlib.import_module("RRDBNet_arch")
                paper_compare_single_case._TORCH_MODULE = torch_mod
                paper_compare_single_case._TORCH_NN_MODULE = nn_mod
                paper_compare_single_case._TORCH_IMPORT_ATTEMPTED = True
                paper_compare_single_case._TORCH_IMPORT_ERROR = None
                paper_compare_single_case._ESRGANRRDBNet = rrdbnet_arch.RRDBNet
                yield torch_mod, rrdbnet_arch
        finally:
            if had_rrdbnet_mod and prior_rrdbnet_mod is not None:
                sys.modules["RRDBNet_arch"] = prior_rrdbnet_mod
            else:
                sys.modules.pop("RRDBNet_arch", None)
            (
                paper_compare_single_case._TORCH_MODULE,
                paper_compare_single_case._TORCH_NN_MODULE,
                paper_compare_single_case._TORCH_IMPORT_ATTEMPTED,
                paper_compare_single_case._TORCH_IMPORT_ERROR,
                paper_compare_single_case._ESRGANRRDBNet,
            ) = saved_globals

    @staticmethod
    def _build_basicsr_esrgan_state_dict(
        torch_mod,
        nf: int = 64,
        nb: int = 23,
        gc: int = 32,
        seed: int = 0,
    ) -> dict[str, object]:
        """Construct a complete BasicSR RRDBNet (body.*) state_dict with exact shapes."""
        rng = np.random.default_rng(seed)

        def make_param(shape: tuple[int, ...]):
            return torch_mod.from_numpy(rng.standard_normal(shape).astype(np.float32) * 0.05)

        state: dict[str, object] = {
            "conv_first.weight": make_param((nf, 3, 3, 3)),
            "conv_first.bias": make_param((nf,)),
        }
        for block_idx in range(nb):
            for rdb_idx in (1, 2, 3):
                for conv_idx in range(1, 6):
                    in_ch = nf + (conv_idx - 1) * gc
                    out_ch = nf if conv_idx == 5 else gc
                    prefix = f"body.{block_idx}.rdb{rdb_idx}.conv{conv_idx}"
                    state[f"{prefix}.weight"] = make_param((out_ch, in_ch, 3, 3))
                    state[f"{prefix}.bias"] = make_param((out_ch,))

        for layer_name in ("conv_body", "conv_up1", "conv_up2", "conv_hr"):
            state[f"{layer_name}.weight"] = make_param((nf, nf, 3, 3))
            state[f"{layer_name}.bias"] = make_param((nf,))
        state["conv_last.weight"] = make_param((3, nf, 3, 3))
        state["conv_last.bias"] = make_param((3,))
        return state

    @staticmethod
    def _build_legacy_model_esrgan_state_dict(
        torch_mod,
        nf: int = 64,
        nb: int = 23,
        gc: int = 32,
        seed: int = 1,
    ) -> dict[str, object]:
        """Construct a complete legacy ESRGAN (model.*) state_dict with exact shapes."""
        rng = np.random.default_rng(seed)

        def make_param(shape: tuple[int, ...]):
            return torch_mod.from_numpy(rng.standard_normal(shape).astype(np.float32) * 0.05)

        state: dict[str, object] = {
            "model.0.weight": make_param((nf, 3, 3, 3)),
            "model.0.bias": make_param((nf,)),
        }
        for block_idx in range(nb):
            for rdb_idx in (1, 2, 3):
                for conv_idx in range(1, 6):
                    in_ch = nf + (conv_idx - 1) * gc
                    out_ch = nf if conv_idx == 5 else gc
                    prefix = f"model.1.sub.{block_idx}.RDB{rdb_idx}.conv{conv_idx}.0"
                    state[f"{prefix}.weight"] = make_param((out_ch, in_ch, 3, 3))
                    state[f"{prefix}.bias"] = make_param((out_ch,))

        state[f"model.1.sub.{nb}.weight"] = make_param((nf, nf, 3, 3))
        state[f"model.1.sub.{nb}.bias"] = make_param((nf,))
        for old_idx in ("model.3", "model.6", "model.8"):
            state[f"{old_idx}.weight"] = make_param((nf, nf, 3, 3))
            state[f"{old_idx}.bias"] = make_param((nf,))
        state["model.10.weight"] = make_param((3, nf, 3, 3))
        state["model.10.bias"] = make_param((3,))
        return state

    def test_normalize_esrgan_state_dict_matches_full_23_block_rrdbnet_strict(self):
        with self._rrdbnet_test_env() as (torch_mod, rrdbnet_arch):
            model = rrdbnet_arch.RRDBNet(3, 3, 64, 23, gc=32)
            expected_state = model.state_dict()
            self.assertEqual(len(expected_state), 702)

            basicsr_state = self._build_basicsr_esrgan_state_dict(
                torch_mod,
                nf=64,
                nb=23,
                gc=32,
                seed=42,
            )
            self.assertEqual(len(basicsr_state), 702)

            normalized = normalize_esrgan_state_dict_keys(basicsr_state)
            self.assertEqual(set(normalized.keys()), set(expected_state.keys()))
            for key, expected_tensor in expected_state.items():
                self.assertEqual(normalized[key].shape, expected_tensor.shape, key)

            missing, unexpected = model.load_state_dict(normalized, strict=True)
            self.assertEqual(missing, [])
            self.assertEqual(unexpected, [])

        self.assertNotIn("torch", sys.modules)

    def test_load_esrgan_model_strict_supports_params_wrappers_and_all_key_layouts(self):
        with self._rrdbnet_test_env() as (torch_mod, rrdbnet_arch), TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            basicsr_params = self._build_basicsr_esrgan_state_dict(torch_mod, seed=10)
            basicsr_ema = self._build_basicsr_esrgan_state_dict(torch_mod, seed=20)
            legacy_state = self._build_legacy_model_esrgan_state_dict(torch_mod, seed=30)
            native_state = rrdbnet_arch.RRDBNet(3, 3, 64, 23, gc=32).state_dict()

            checkpoints = {
                "basicsr_params.pth": {"params": basicsr_params},
                "basicsr_ema.pth": {"params_ema": basicsr_ema, "params": basicsr_params},
                "basicsr_empty_ema.pth": {"params_ema": {}, "params": basicsr_params},
                "legacy_dataparallel.pth": {
                    "state_dict": {f"module.{k}": v for k, v in legacy_state.items()}
                },
                "native_rrdb.pth": native_state,
            }
            for filename, payload in checkpoints.items():
                ckpt_path = (tmp_path / filename).resolve()
                ckpt_path.write_bytes(b"stub")
                torch_mod._checkpoint_registry[str(ckpt_path)] = payload

            loaded_params = load_esrgan_model(tmp_path / "basicsr_params.pth", "cpu")
            self.assertFalse(loaded_params.training)
            np.testing.assert_allclose(
                loaded_params.state_dict()["RRDB_trunk.22.RDB3.conv5.weight"].numpy(),
                basicsr_params["body.22.rdb3.conv5.weight"].numpy(),
            )

            loaded_ema = load_esrgan_model(tmp_path / "basicsr_ema.pth", "cpu")
            np.testing.assert_allclose(
                loaded_ema.state_dict()["trunk_conv.weight"].numpy(),
                basicsr_ema["conv_body.weight"].numpy(),
            )

            loaded_empty_ema = load_esrgan_model(tmp_path / "basicsr_empty_ema.pth", "cpu")
            np.testing.assert_allclose(
                loaded_empty_ema.state_dict()["HRconv.bias"].numpy(),
                basicsr_params["conv_hr.bias"].numpy(),
            )

            loaded_legacy = load_esrgan_model(tmp_path / "legacy_dataparallel.pth", "cpu")
            np.testing.assert_allclose(
                loaded_legacy.state_dict()["trunk_conv.weight"].numpy(),
                legacy_state["model.1.sub.23.weight"].numpy(),
            )

            loaded_native = load_esrgan_model(tmp_path / "native_rrdb.pth", "cpu")
            self.assertEqual(len(loaded_native.state_dict()), 702)

            unwrapped = unwrap_checkpoint_state_dict(
                {"state_dict": {"params_ema": {"module.conv_first.weight": "ok"}}}
            )
            self.assertEqual(unwrapped, {"conv_first.weight": "ok"})

    def test_rrdbnet_forward_math_matches_basicsr_esrgan_reference(self):
        with self._rrdbnet_test_env() as (torch_mod, rrdbnet_arch):
            self.assertAlmostEqual(rrdbnet_arch.RESIDUAL_SCALE, 0.2)
            basicsr_state = self._build_basicsr_esrgan_state_dict(
                torch_mod,
                nf=4,
                nb=2,
                gc=2,
                seed=7,
            )
            local_model = rrdbnet_arch.RRDBNet(3, 3, 4, 2, gc=2)
            local_model.load_state_dict(
                normalize_esrgan_state_dict_keys(basicsr_state),
                strict=True,
            )
            local_model.eval()

            rng = np.random.default_rng(99)
            x_tensor = torch_mod.from_numpy(rng.uniform(0.0, 1.0, size=(1, 3, 4, 4)).astype(np.float32))
            local_out = local_model(x_tensor).numpy()

            # Reference BasicSR RRDBNet forward pass directly using unmapped body.* weights
            nn_mod = torch_mod.nn
            F_mod = nn_mod.functional
            lrelu = nn_mod.LeakyReLU(negative_slope=0.2, inplace=True)

            def apply_conv(inp, prefix: str):
                conv = nn_mod.Conv2d(
                    basicsr_state[f"{prefix}.weight"].shape[1],
                    basicsr_state[f"{prefix}.weight"].shape[0],
                    3,
                    1,
                    1,
                )
                conv.weight.copy_from(basicsr_state[f"{prefix}.weight"])
                conv.bias.copy_from(basicsr_state[f"{prefix}.bias"])
                return conv(inp)

            feat = apply_conv(x_tensor, "conv_first")
            body_feat = feat
            for block_idx in range(2):
                rrdb_in = body_feat
                rdb_out = rrdb_in
                for rdb_idx in (1, 2, 3):
                    x0 = rdb_out
                    x1 = lrelu(apply_conv(x0, f"body.{block_idx}.rdb{rdb_idx}.conv1"))
                    x2 = lrelu(apply_conv(torch_mod.cat((x0, x1), 1), f"body.{block_idx}.rdb{rdb_idx}.conv2"))
                    x3 = lrelu(apply_conv(torch_mod.cat((x0, x1, x2), 1), f"body.{block_idx}.rdb{rdb_idx}.conv3"))
                    x4 = lrelu(apply_conv(torch_mod.cat((x0, x1, x2, x3), 1), f"body.{block_idx}.rdb{rdb_idx}.conv4"))
                    x5 = apply_conv(torch_mod.cat((x0, x1, x2, x3, x4), 1), f"body.{block_idx}.rdb{rdb_idx}.conv5")
                    rdb_out = x5 * 0.2 + x0
                body_feat = rdb_out * 0.2 + rrdb_in
            feat = feat + apply_conv(body_feat, "conv_body")
            feat = lrelu(apply_conv(F_mod.interpolate(feat, scale_factor=2, mode="nearest"), "conv_up1"))
            feat = lrelu(apply_conv(F_mod.interpolate(feat, scale_factor=2, mode="nearest"), "conv_up2"))
            basicsr_out = apply_conv(lrelu(apply_conv(feat, "conv_hr")), "conv_last").numpy()

            self.assertEqual(local_out.shape, (1, 3, 16, 16))
            np.testing.assert_allclose(local_out, basicsr_out, rtol=1e-6, atol=1e-6)

    def test_torch_missing_guard_raises_import_error_cleanly(self):
        with patch.object(
            paper_compare_single_case,
            "load_optional_torch_modules",
            return_value=(None, None),
        ):
            with self.assertRaisesRegex(ImportError, "PyTorch is required"):
                resolve_device("cpu")
            with self.assertRaisesRegex(ImportError, "PyTorch is required"):
                load_esrgan_model(Path("missing.pth"), "cpu")

    def test_load_and_save_image_bgr_support_windows_chinese_paths_and_bit_depth(self):
        with TemporaryDirectory() as tmp_dir:
            chinese_dir = Path(tmp_dir) / "论文对比_中文路径测试" / "子目录_图像读写"
            bgr_path = chinese_dir / "彩色样本_0844.png"
            bgr_image = np.zeros((10, 12, 3), dtype=np.uint8)
            bgr_image[:, :, 0] = 35
            bgr_image[:, :, 1] = 140
            bgr_image[:, :, 2] = 225
            bgr_image[2:6, 3:9] = np.array([210, 80, 15], dtype=np.uint8)

            saved_path = save_image_bgr(bgr_path, bgr_image)
            self.assertEqual(saved_path, bgr_path)
            self.assertTrue(bgr_path.is_file())

            reloaded_bgr = load_image_bgr(bgr_path)
            np.testing.assert_array_equal(reloaded_bgr, bgr_image)

            # Verify 16-bit PNG preservation via flags=cv2.IMREAD_UNCHANGED and 8-bit default
            uint16_path = chinese_dir / "十六位样本_16bit.png"
            uint16_image = np.linspace(0, 65535, num=6 * 8 * 3, dtype=np.uint16).reshape(6, 8, 3)
            save_image_bgr(uint16_path, uint16_image)
            reloaded_uint16 = load_image_bgr(uint16_path, flags=cv2.IMREAD_UNCHANGED)
            self.assertEqual(reloaded_uint16.dtype, np.uint16)
            np.testing.assert_array_equal(reloaded_uint16, uint16_image)
            reloaded_color8 = load_image_bgr(uint16_path)
            self.assertEqual(reloaded_color8.dtype, np.uint8)
            self.assertEqual(reloaded_color8.shape, (6, 8, 3))

            # Verify RuntimeError semantics on missing/corrupt/invalid inputs
            with self.assertRaises(RuntimeError):
                load_image_bgr(chinese_dir / "不存在的图片.png")

            empty_png = chinese_dir / "损坏空文件.png"
            empty_png.write_bytes(b"")
            with self.assertRaises(RuntimeError):
                load_image_bgr(empty_png)

            with self.assertRaises(RuntimeError):
                save_image_bgr(chinese_dir / "无后缀文件", bgr_image)

    def test_generate_single_case_comparison_end_to_end_under_chinese_directory_without_torch(self):
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "论文对比_中文路径测试"
            lr_path = root / "输入低清_LR" / "老照片案例_0844x4.png"
            hr_path = root / "参考真值_HR" / "老照片案例_0844.png"
            output_dir = root / "输出结果_论文图表"
            model_dir = root / "模型缓存目录"

            rng = np.random.default_rng(123)
            lr_image = rng.integers(20, 235, size=(16, 20, 3), dtype=np.uint8)
            hr_image = bicubic_upscale_to_size(lr_image, (64, 80))
            save_image_bgr(lr_path, lr_image)
            save_image_bgr(hr_path, hr_image)

            (hr_path.parent / "meta.json").write_text(
                json.dumps(
                    {
                        "paper_compare_focus_boxes": [
                            [0.15, 0.15, 0.25, 0.25],
                            [0.50, 0.45, 0.30, 0.30],
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # Pre-populate dummy weight files so ensure_model_files resolves locally under Chinese path
            for model_file in build_model_file_map(model_dir).values():
                model_file.parent.mkdir(parents=True, exist_ok=True)
                model_file.write_bytes(b"dummy-weight")
            self.assertEqual(set(build_model_file_map(model_dir).keys()), set(MODEL_SPECS.keys()))

            def fake_sr_runner(method_label: str, delta: int):
                def _runner(lr_bgr, hr_bgr, _model_path, _device):
                    upscaled = bicubic_upscale_to_size(lr_bgr, hr_bgr.shape[:2])
                    adjusted = np.clip(upscaled.astype(np.int16) + delta, 0, 255).astype(np.uint8)
                    return build_method_result(method_label, adjusted, hr_bgr)

                return _runner

            with (
                patch(
                    "paper_compare_single_case._structural_similarity",
                    side_effect=self._fake_structural_similarity,
                ),
                patch("paper_compare_single_case.resolve_device", return_value="cpu"),
                patch(
                    "paper_compare_single_case.run_srcnn_method",
                    side_effect=fake_sr_runner("SRCNN x4", 3),
                ),
                patch(
                    "paper_compare_single_case.run_esrgan_method",
                    side_effect=fake_sr_runner("ESRGAN x4", -4),
                ),
                patch(
                    "paper_compare_single_case.run_realesrgan_method",
                    side_effect=fake_sr_runner("Real-ESRGAN x4", 2),
                ),
            ):
                summary = generate_single_case_comparison(
                    lr_path=lr_path,
                    hr_path=hr_path,
                    output_dir=output_dir,
                    model_dir=model_dir,
                    device_name="cpu",
                    display_max_height=80,
                )

            output_files = summary["output_files"]
            for key in ("input", "bicubic", "srcnn", "esrgan", "realesrgan"):
                self.assertTrue(output_files[key].is_file(), key)
                reloaded = load_image_bgr(output_files[key])
                self.assertEqual(reloaded.shape, (64, 80, 3), key)

            comparison_img = load_image_bgr(output_files["comparison"])
            self.assertGreater(comparison_img.shape[0], 350)
            self.assertGreater(comparison_img.shape[1], 1200)

            metrics_payload = json.loads(
                output_files["metrics_json"].read_text(encoding="utf-8")
            )
            self.assertIn("论文对比_中文路径测试", metrics_payload["lr_path"])
            self.assertIn("论文对比_中文路径测试", metrics_payload["hr_path"])
            self.assertEqual(
                [m["name"] for m in metrics_payload["methods"]],
                ["Bicubic x4", "SRCNN x4", "ESRGAN x4", "Real-ESRGAN x4"],
            )
            for method_entry in metrics_payload["methods"]:
                self.assertIsNotNone(method_entry["ssim"])

            metrics_text = output_files["metrics_txt"].read_text(encoding="utf-8")
            self.assertIn("论文对比_中文路径测试", metrics_text)
            self.assertIn("ESRGAN x4", metrics_text)


if __name__ == "__main__":
    unittest.main()
