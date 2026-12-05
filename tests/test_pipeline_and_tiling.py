import contextlib
import importlib
import importlib.util
import os
import sys
import threading
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TK_GUI_PATH = PROJECT_ROOT / "(gui)super-resolution processing.py"


def _build_fake_torch_modules():
    """Create minimal numpy-backed torch & torch.nn stubs with strict UNet shape checks."""

    class FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        @property
        def shape(self):
            return self._arr.shape

        @property
        def ndim(self):
            return self._arr.ndim

        @property
        def dtype(self):
            return self._arr.dtype

        def __getitem__(self, item):
            return FakeTensor(self._arr[item])

        def unsqueeze(self, dim: int):
            return FakeTensor(np.expand_dims(self._arr, axis=dim))

        def squeeze(self, dim=None):
            if dim is None:
                return FakeTensor(np.squeeze(self._arr))
            return FakeTensor(np.squeeze(self._arr, axis=dim))

        def to(self, *args, **kwargs):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class FakeDevice:
        def __init__(self, spec="cpu"):
            text = str(spec)
            self._text = text
            self.type = text.split(":")[0]

        def __str__(self):
            return self._text

    class Module:
        def __init__(self):
            pass

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

        def named_modules(self, prefix=""):
            yield prefix, self
            for name, val in self.__dict__.items():
                if isinstance(val, Module):
                    sub_prefix = f"{prefix}.{name}" if prefix else name
                    yield from val.named_modules(sub_prefix)

        def load_state_dict(self, state_dict, strict=True):
            return None

        def to(self, *args, **kwargs):
            return self

        def eval(self):
            return self

    class Sequential(Module):
        def __init__(self, *layers):
            super().__init__()
            self._layers = list(layers)

        def forward(self, x):
            out = x
            for layer in self._layers:
                out = layer(out)
            return out

    class ReLU(Module):
        def __init__(self, inplace=False):
            super().__init__()

        def forward(self, x: FakeTensor) -> FakeTensor:
            return FakeTensor(np.maximum(x._arr, 0.0))

    class Conv2d(Module):
        def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
            self.stride = stride if isinstance(stride, int) else stride[0]
            self.padding = padding if isinstance(padding, int) else padding[0]
            self._hooks = []

        def register_forward_hook(self, fn):
            self._hooks.append(fn)

            class _Handle:
                def __init__(self, hooks, hook):
                    self._hooks = hooks
                    self._hook = hook

                def remove(self):
                    if self._hook in self._hooks:
                        self._hooks.remove(self._hook)

            return _Handle(self._hooks, fn)

        def forward(self, x: FakeTensor) -> FakeTensor:
            arr = x._arr
            if arr.shape[1] != self.in_channels:
                raise RuntimeError(
                    f"Channel mismatch in Conv2d: expected {self.in_channels}, got {arr.shape[1]}"
                )
            n, _, h, w = arr.shape
            h_out = (h + 2 * self.padding - self.kernel_size) // self.stride + 1
            w_out = (w + 2 * self.padding - self.kernel_size) // self.stride + 1
            if h_out <= 0 or w_out <= 0:
                raise RuntimeError(f"Invalid Conv2d output spatial size: {(h_out, w_out)}")
            # Preserve local spatial intensity so scratch signal coordinates survive end-to-end
            mean_ch = np.mean(arr, axis=1, keepdims=True)
            if (h_out, w_out) != (h, w):
                resized = np.empty((n, 1, h_out, w_out), dtype=np.float32)
                for idx in range(n):
                    resized[idx, 0] = cv2.resize(
                        mean_ch[idx, 0], (w_out, h_out), interpolation=cv2.INTER_LINEAR
                    )
                mean_ch = resized
            if self.out_channels == 1 and self.kernel_size == 1:
                # Map [0, 1] normalized intensity to logits around 0.5
                logits = (mean_ch - 0.5) * 8.0
                out = FakeTensor(logits)
            else:
                out = FakeTensor(np.repeat(mean_ch, self.out_channels, axis=1))
            for hook in list(self._hooks):
                hook(self, (x,), out)
            return out

    class MaxPool2d(Module):
        def __init__(self, kernel_size=2, stride=None):
            super().__init__()
            self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
            self.stride = (
                self.kernel_size
                if stride is None
                else (stride if isinstance(stride, int) else stride[0])
            )

        def forward(self, x: FakeTensor) -> FakeTensor:
            arr = x._arr
            n, c, h, w = arr.shape
            k = self.kernel_size
            s = self.stride
            if h < k or w < k or s != k:
                h_out = (h - k) // s + 1 if h >= k else 0
                w_out = (w - k) // s + 1 if w >= k else 0
                if h_out <= 0 or w_out <= 0:
                    raise RuntimeError(
                        f"Given input size ({c}x{h}x{w}), calculated output size ({c}x{h_out}x{w_out}) is too small"
                    )
            h_out = h // k
            w_out = w // k
            cropped = arr[:, :, : h_out * k, : w_out * k]
            pooled = cropped.reshape(n, c, h_out, k, w_out, k).max(axis=(3, 5))
            return FakeTensor(pooled)

    class ConvTranspose2d(Module):
        def __init__(self, in_channels, out_channels, kernel_size=2, stride=2):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
            self.stride = stride if isinstance(stride, int) else stride[0]

        def forward(self, x: FakeTensor) -> FakeTensor:
            arr = x._arr
            if arr.shape[1] != self.in_channels:
                raise RuntimeError(
                    f"Channel mismatch in ConvTranspose2d: expected {self.in_channels}, got {arr.shape[1]}"
                )
            mean_ch = np.mean(arr, axis=1, keepdims=True)
            up = np.repeat(np.repeat(mean_ch, self.stride, axis=2), self.stride, axis=3)
            return FakeTensor(np.repeat(up, self.out_channels, axis=1))

    def fake_cat(tensors, dim=0):
        if not tensors:
            raise ValueError("torch.cat expected a non-empty list of tensors")
        ref = tensors[0]._arr
        ndim = ref.ndim
        norm_dim = dim if dim >= 0 else ndim + dim
        for idx, t in enumerate(tensors[1:], start=1):
            if t._arr.ndim != ndim:
                raise RuntimeError("Tensors must have same number of dimensions")
            for axis in range(ndim):
                if axis != norm_dim and t._arr.shape[axis] != ref.shape[axis]:
                    raise RuntimeError(
                        f"Sizes of tensors must match except in dimension {norm_dim}. "
                        f"Expected size {ref.shape[axis]} but got size {t._arr.shape[axis]} "
                        f"for tensor number {idx} in the list."
                    )
        return FakeTensor(np.concatenate([t._arr for t in tensors], axis=norm_dim))

    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")

    nn_mod.Module = Module
    nn_mod.Sequential = Sequential
    nn_mod.ReLU = ReLU
    nn_mod.Conv2d = Conv2d
    nn_mod.MaxPool2d = MaxPool2d
    nn_mod.ConvTranspose2d = ConvTranspose2d

    torch_mod.Tensor = FakeTensor
    torch_mod.nn = nn_mod
    torch_mod.device = FakeDevice
    torch_mod.float16 = "float16"
    torch_mod.float32 = "float32"
    torch_mod.__version__ = "2.0.0-stub"
    torch_mod.version = types.SimpleNamespace(cuda=None)
    torch_mod.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: None,
        mem_get_info=lambda: (4096 * 1024 * 1024, 8192 * 1024 * 1024),
    )
    torch_mod.from_numpy = lambda arr: FakeTensor(arr)
    torch_mod.is_tensor = lambda obj: isinstance(obj, FakeTensor)
    torch_mod.no_grad = contextlib.nullcontext
    torch_mod.sigmoid = lambda t: FakeTensor(
        1.0 / (1.0 + np.exp(-np.clip(t._arr, -60.0, 60.0)))
    )
    torch_mod.cat = fake_cat
    torch_mod.load = lambda *args, **kwargs: {}

    return torch_mod, nn_mod


def _build_fake_pyside6_modules():
    """Create minimal PySide6.QtGui QImage & QPixmap stubs that inspect raw RGB888 buffers."""

    class FakeQImage:
        class Format:
            Format_RGB888 = "RGB888"

        Format_RGB888 = Format.Format_RGB888

        def __init__(self, data=None, width=0, height=0, bytes_per_line=0, fmt=None):
            if data is None:
                self._buf = b""
                self._width = 0
                self._height = 0
                self._bpl = 0
                self._fmt = fmt
            else:
                raw = memoryview(data).tobytes()
                expected = int(height) * int(bytes_per_line)
                # Mirror Qt QImage buffer semantics: reads height * bytes_per_line bytes
                if len(raw) < expected:
                    raise ValueError(
                        f"Buffer too small for QImage: got {len(raw)}, expected >= {expected}"
                    )
                self._buf = raw[:expected]
                self._raw_input_nbytes = len(raw)
                self._width = int(width)
                self._height = int(height)
                self._bpl = int(bytes_per_line)
                self._fmt = fmt

        def isNull(self) -> bool:
            return self._width <= 0 or self._height <= 0 or len(self._buf) == 0

        def width(self) -> int:
            return self._width

        def height(self) -> int:
            return self._height

        def bytesPerLine(self) -> int:
            return self._bpl

        def format(self):
            return self._fmt

        def bits(self):
            return memoryview(self._buf)

        def copy(self):
            cloned = FakeQImage()
            cloned._buf = bytes(self._buf)
            cloned._raw_input_nbytes = getattr(self, "_raw_input_nbytes", len(self._buf))
            cloned._width = self._width
            cloned._height = self._height
            cloned._bpl = self._bpl
            cloned._fmt = self._fmt
            return cloned

        def convertToFormat(self, fmt):
            cloned = self.copy()
            cloned._fmt = fmt
            return cloned

    class FakeQPixmap:
        def __init__(self, qimg=None):
            self._qimg = qimg.copy() if qimg is not None else FakeQImage()

        @classmethod
        def fromImage(cls, qimg: FakeQImage):
            return cls(qimg)

        def isNull(self) -> bool:
            return self._qimg.isNull()

        def toImage(self) -> FakeQImage:
            return self._qimg.copy()

    pyside_mod = types.ModuleType("PySide6")
    qtgui_mod = types.ModuleType("PySide6.QtGui")
    qtgui_mod.QImage = FakeQImage
    qtgui_mod.QPixmap = FakeQPixmap
    pyside_mod.QtGui = qtgui_mod
    return pyside_mod, qtgui_mod


def _build_fake_esrgan_and_ctk_modules():
    """Create RealESRGANer, RRDBNet, and customtkinter stubs."""

    class MockRRDBNet:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def named_modules(self):
            return []

    class MockRealESRGANer:
        instances = []

        def __init__(
            self,
            scale,
            model_path,
            dni_weight=None,
            model=None,
            tile=0,
            tile_pad=10,
            pre_pad=0,
            half=False,
            device=None,
            gpu_id=None,
        ):
            self.scale = scale
            self.model_path = model_path
            self.model = model
            # Match upstream realesrgan.RealESRGANer: stores `tile` arg on `self.tile_size`!
            self.tile_size = tile
            self.tile_pad = tile_pad
            self.pre_pad = pre_pad
            self.half = half
            self.device = device
            self.observed_calls = []
            MockRealESRGANer.instances.append(self)

        def enhance(self, img, outscale=None):
            s = int(outscale or self.scale)
            self.observed_calls.append(
                {
                    "tile_size": self.tile_size,
                    "tile_attr": getattr(self, "tile", None),
                    "shape": img.shape,
                    "outscale": s,
                }
            )
            h, w = img.shape[:2]
            out = cv2.resize(img, (w * s, h * s), interpolation=cv2.INTER_NEAREST)
            return out, None

    basicsr_mod = types.ModuleType("basicsr")
    archs_mod = types.ModuleType("basicsr.archs")
    rrdb_mod = types.ModuleType("basicsr.archs.rrdbnet_arch")
    rrdb_mod.RRDBNet = MockRRDBNet
    archs_mod.rrdbnet_arch = rrdb_mod
    basicsr_mod.archs = archs_mod

    realesrgan_mod = types.ModuleType("realesrgan")
    realesrgan_mod.RealESRGANer = MockRealESRGANer

    ctk_mod = types.ModuleType("customtkinter")

    class _DummyCTkBase:
        def __init__(self, *args, **kwargs):
            pass

    ctk_mod.CTk = _DummyCTkBase
    ctk_mod.CTkToplevel = _DummyCTkBase
    ctk_mod.CTkFrame = _DummyCTkBase
    ctk_mod.CTkLabel = _DummyCTkBase
    ctk_mod.CTkButton = _DummyCTkBase
    ctk_mod.CTkEntry = _DummyCTkBase
    ctk_mod.CTkSlider = _DummyCTkBase
    ctk_mod.CTkSwitch = _DummyCTkBase
    ctk_mod.CTkOptionMenu = _DummyCTkBase
    ctk_mod.CTkProgressBar = _DummyCTkBase
    ctk_mod.CTkImage = _DummyCTkBase
    ctk_mod.BooleanVar = _DummyCTkBase
    ctk_mod.DoubleVar = _DummyCTkBase
    ctk_mod.IntVar = _DummyCTkBase
    ctk_mod.StringVar = _DummyCTkBase
    ctk_mod.set_appearance_mode = lambda *args, **kwargs: None
    ctk_mod.set_default_color_theme = lambda *args, **kwargs: None

    ctk_win_mod = types.ModuleType("customtkinter.windows")
    ctk_widgets_mod = types.ModuleType("customtkinter.windows.widgets")
    ctk_app_mode_mod = types.ModuleType("customtkinter.windows.widgets.appearance_mode")
    ctk_app_mode_mod.AppearanceModeTracker = types.SimpleNamespace(
        add=lambda *args, **kwargs: None,
        remove=lambda *args, **kwargs: None,
    )
    ctk_widgets_mod.appearance_mode = ctk_app_mode_mod
    ctk_win_mod.widgets = ctk_widgets_mod
    ctk_mod.windows = ctk_win_mod

    return (
        MockRealESRGANer,
        {
            "basicsr": basicsr_mod,
            "basicsr.archs": archs_mod,
            "basicsr.archs.rrdbnet_arch": rrdb_mod,
            "realesrgan": realesrgan_mod,
            "customtkinter": ctk_mod,
            "customtkinter.windows": ctk_win_mod,
            "customtkinter.windows.widgets": ctk_widgets_mod,
            "customtkinter.windows.widgets.appearance_mode": ctk_app_mode_mod,
        },
    )


class ScopedPipelineStubTestCase(unittest.TestCase):
    """Base test case installing scoped sys.modules stubs and restoring sys.modules cleanly."""

    def setUp(self):
        saved_modules = dict(sys.modules)

        def _restore():
            sys.modules.clear()
            sys.modules.update(saved_modules)

        self.addCleanup(_restore)

        for mod_name in list(sys.modules.keys()):
            if mod_name == "gui_pyside" or mod_name.startswith(
                (
                    "gui_pyside.",
                    "torch",
                    "PySide6",
                    "basicsr",
                    "realesrgan",
                    "customtkinter",
                    "_tk_sr_gui_under_test",
                )
            ):
                sys.modules.pop(mod_name, None)

        self.torch_mod, self.nn_mod = _build_fake_torch_modules()
        self.pyside_mod, self.qtgui_mod = _build_fake_pyside6_modules()
        self.MockRealESRGANer, extra_mods = _build_fake_esrgan_and_ctk_modules()

        sys.modules["torch"] = self.torch_mod
        sys.modules["torch.nn"] = self.nn_mod
        sys.modules["PySide6"] = self.pyside_mod
        sys.modules["PySide6.QtGui"] = self.qtgui_mod
        sys.modules.update(extra_mods)


class TestAutoTileSizeWiring(ScopedPipelineStubTestCase):
    def test_pyside_model_manager_sets_and_resets_upsampler_tile_size(self):
        models_mod = importlib.import_module("gui_pyside.models")
        proc_mod = importlib.import_module("gui_pyside.processing")

        with TemporaryDirectory() as tmp_dir:
            weight_path = os.path.join(tmp_dir, "RealESRGAN_x4plus.pth")
            with open(weight_path, "wb") as f:
                f.write(b"stub_weights")

            manager = models_mod.ModelManager(
                device=self.torch_mod.device("cpu"),
                model_folder=tmp_dir,
            )
            manager.load_esrgan(scale=4)

            self.assertIsNotNone(manager.upsampler)
            self.assertEqual(manager.upsampler.tile_size, 0)
            self.assertEqual(manager.upsampler.tile, 0)

            # Large image triggers auto_tile_size == 256 on CPU (600*600*16 > 1024*1024)
            large_img = np.zeros((600, 600, 3), dtype=np.uint8)
            tile_large = proc_mod.auto_tile_size(600, 600, scale=4)
            self.assertEqual(tile_large, 256)

            sr_large, _ = manager.enhance(large_img, scale=4, tile=tile_large)
            self.assertEqual(sr_large.shape, (2400, 2400, 3))
            self.assertEqual(manager.upsampler.observed_calls[-1]["tile_size"], 256)
            self.assertEqual(manager.upsampler.tile_size, 256)
            self.assertEqual(manager.upsampler.tile, 256)

            # Subsequent small image resets tile_size back to 0
            small_img = np.zeros((64, 64, 3), dtype=np.uint8)
            tile_small = proc_mod.auto_tile_size(64, 64, scale=4)
            self.assertEqual(tile_small, 0)

            sr_small, _ = manager.enhance(small_img, scale=4, tile=tile_small)
            self.assertEqual(sr_small.shape, (256, 256, 3))
            self.assertEqual(manager.upsampler.observed_calls[-1]["tile_size"], 0)
            self.assertEqual(manager.upsampler.tile_size, 0)
            self.assertEqual(manager.upsampler.tile, 0)

            # Passing tile=None also safely resets tile_size to 0
            manager.enhance(small_img, scale=4, tile=None)
            self.assertEqual(manager.upsampler.observed_calls[-1]["tile_size"], 0)
            self.assertEqual(manager.upsampler.tile_size, 0)

    def test_tk_gui_process_image_sets_and_resets_upsampler_tile_size(self):
        spec = importlib.util.spec_from_file_location("_tk_sr_gui_under_test", TK_GUI_PATH)
        self.assertIsNotNone(spec)
        tk_mod = importlib.util.module_from_spec(spec)
        sys.modules["_tk_sr_gui_under_test"] = tk_mod
        spec.loader.exec_module(tk_mod)

        with TemporaryDirectory() as tmp_dir:
            weight_path = os.path.join(tmp_dir, "RealESRGAN_x4plus.pth")
            with open(weight_path, "wb") as f:
                f.write(b"stub_weights")

            run_dir = os.path.join(tmp_dir, "run_out")
            os.makedirs(run_dir, exist_ok=True)

            app = tk_mod.ModernApp.__new__(tk_mod.ModernApp)
            app._state_lock = threading.Lock()
            app._model_lock = threading.Lock()
            app._current_run_id = 1
            app.model_folder = tmp_dir
            app.device = self.torch_mod.device("cpu")
            app.scale_factor = 4
            app.upsampler = None
            app.model = None
            app.face_enhancer = None
            app.face_enhancer_scale = None
            app.hook_handles = []
            app.feature_maps = []
            app.max_feature_maps = 6
            app.img_output = None
            app.img_gt = None
            app.gt_path = None
            app.batch_output_dir = run_dir
            app.cancel_requested = False
            app.processing_start_time = None
            app.last_processing_durations = []
            app.compare_hold_active = False
            app.is_processing = False
            app.batch_index = 0
            app.batch_total = 2
            app.status_label = types.SimpleNamespace(configure=lambda **kw: None)
            app.progress_bar = types.SimpleNamespace(set=lambda v: None)
            app.scale_combo = types.SimpleNamespace(configure=lambda **kw: None)
            app.lbl_filename_out = types.SimpleNamespace(configure=lambda **kw: None)
            app._after_for_run = lambda *args, **kwargs: None
            app.report_progress = lambda *args, **kwargs: None
            app._cancel_success_render_jobs = lambda: None
            app.write_run_log = lambda *args, **kwargs: None
            app.start_run_record = lambda run_root=None, ui_run_id=None: ("run1", run_dir)

            app.load_model()
            self.assertIsNotNone(app.upsampler)
            self.assertEqual(app.upsampler.tile_size, 0)
            self.assertEqual(app.upsampler.tile, 0)

            opts = {
                "face_enhance": False,
                "natural_blend": 0.0,
                "texture_boost": 0.0,
                "film_grain": 0.0,
                "scratch_repair": False,
            }

            # Large input -> auto_tile_size(600, 600, 4) == 256 -> upsampler.tile_size == 256
            app.img_input = np.zeros((600, 600, 3), dtype=np.uint8)
            app.input_path = os.path.join(tmp_dir, "large.png")
            app.process_image(batch_mode=True, ui_run_id=1, run_options=opts)
            self.assertEqual(app.upsampler.observed_calls[-1]["tile_size"], 256)
            self.assertEqual(app.upsampler.tile_size, 256)
            self.assertEqual(app.upsampler.tile, 256)

            # Small input -> auto_tile_size(64, 64, 4) == 0 -> upsampler.tile_size resets to 0
            app.img_input = np.zeros((64, 64, 3), dtype=np.uint8)
            app.input_path = os.path.join(tmp_dir, "small.png")
            app.process_image(batch_mode=True, ui_run_id=2, run_options=opts)
            self.assertEqual(app.upsampler.observed_calls[-1]["tile_size"], 0)
            self.assertEqual(app.upsampler.tile_size, 0)
            self.assertEqual(app.upsampler.tile, 0)


class TestScratchUNetPaddingAndCropping(ScopedPipelineStubTestCase):
    def _make_unpadded_strict_unet(self):
        """Simulate original unpadded 3x floor-by-2 pool + 3x *2 upsample skip-cat UNet."""
        nn = self.nn_mod
        torch = self.torch_mod

        class StrictUnpaddedUNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.pool = nn.MaxPool2d(2)
                self.up3 = nn.ConvTranspose2d(1, 1, kernel_size=2, stride=2)
                self.up2 = nn.ConvTranspose2d(2, 1, kernel_size=2, stride=2)
                self.up1 = nn.ConvTranspose2d(2, 1, kernel_size=2, stride=2)
                self.out = nn.Conv2d(2, 1, kernel_size=1)

            def forward(self, x):
                d1 = x
                d2 = self.pool(d1)
                d3 = self.pool(d2)
                b = self.pool(d3)
                u3 = torch.cat([self.up3(b), d3], dim=1)
                u2 = torch.cat([self.up2(u3), d2], dim=1)
                u1 = torch.cat([self.up1(u2), d1], dim=1)
                return self.out(u1)

        return StrictUnpaddedUNet()

    def test_unpadded_skip_cat_raises_on_non_multiple_of_8_and_succeeds_via_predict_scratch_mask(
        self,
    ):
        proc_mod = importlib.import_module("gui_pyside.processing")
        strict_raw_unet = self._make_unpadded_strict_unet()
        device = self.torch_mod.device("cpu")

        # Confirm strict unpadded UNet genuinely fails when fed raw 480x641 and 5x7 tensors
        with self.assertRaises(RuntimeError):
            raw_641x480 = self.torch_mod.from_numpy(np.zeros((1, 1, 480, 641), dtype=np.float32))
            strict_raw_unet(raw_641x480)

        with self.assertRaises(RuntimeError):
            raw_7x5 = self.torch_mod.from_numpy(np.zeros((1, 1, 5, 7), dtype=np.float32))
            strict_raw_unet(raw_7x5)

        # Through predict_scratch_mask (and ScratchUNet), 641x480 (H=480, W=641), 7x5 (H=5, W=7),
        # and 640x480 (H=480, W=640) all succeed and return exact (H, W) masks!
        for width, height in ((641, 480), (7, 5), (640, 480)):
            with self.subTest(width=width, height=height):
                bgr = np.zeros((height, width, 3), dtype=np.uint8)
                # Place a bright scratch pixel at the bottom-right corner (including odd boundary)
                bgr[height - 1, width - 1] = (255, 255, 255)

                mask_from_strict = proc_mod.predict_scratch_mask(
                    bgr, strict_raw_unet, device, threshold=0.5
                )
                self.assertIsNotNone(mask_from_strict)
                self.assertEqual(mask_from_strict.shape, (height, width))
                self.assertEqual(mask_from_strict.dtype, np.uint8)
                self.assertEqual(int(mask_from_strict[height - 1, width - 1]), 255)
                self.assertEqual(int(mask_from_strict[0, 0]), 0)

                scratch_unet = proc_mod.ScratchUNet()
                # Direct ScratchUNet.forward on unpadded tensor also succeeds and preserves (H, W)
                direct_in = self.torch_mod.from_numpy(
                    np.zeros((1, 1, height, width), dtype=np.float32)
                )
                direct_out = scratch_unet(direct_in)
                self.assertEqual(direct_out.shape, (1, 1, height, width))

                mask_from_unet = proc_mod.predict_scratch_mask(
                    bgr, scratch_unet, device, threshold=0.5
                )
                self.assertEqual(mask_from_unet.shape, (height, width))
                self.assertEqual(mask_from_unet.dtype, np.uint8)

                repaired = proc_mod.apply_scratch_repair(
                    bgr, scratch_unet, device, threshold=0.5, inpaint_radius=3
                )
                self.assertEqual(repaired.shape, (height, width, 3))
                self.assertEqual(repaired.dtype, np.uint8)


class TestUint16NormalizationAndPreview(ScopedPipelineStubTestCase):
    def test_16bit_png_read_unsharp_and_qpixmap_preserve_monotonic_gradient(self):
        utils_mod = importlib.import_module("gui_pyside.utils")
        proc_mod = importlib.import_module("gui_pyside.processing")

        # Construct a real 16-bit 0..65535 horizontal gradient (64x256, 3-channel BGR)
        ramp_16 = (np.arange(256, dtype=np.uint16) * np.uint16(257))[np.newaxis, :]
        grad16_gray = np.repeat(ramp_16, 64, axis=0)
        grad16_bgr = np.stack([grad16_gray, grad16_gray, grad16_gray], axis=2)
        self.assertEqual(grad16_bgr.dtype, np.uint16)
        self.assertEqual(int(grad16_bgr.min()), 0)
        self.assertEqual(int(grad16_bgr.max()), 65535)

        with TemporaryDirectory() as tmp_dir:
            png_path = os.path.join(tmp_dir, "gradient_16bit_测试.png")
            ok, encoded = cv2.imencode(".png", grad16_bgr)
            self.assertTrue(ok)
            encoded.tofile(png_path)

            # Sanity check that the encoded PNG on disk really decodes as uint16
            raw_decoded = cv2.imdecode(np.fromfile(png_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(raw_decoded.dtype, np.uint16)
            self.assertEqual(int(raw_decoded.max()), 65535)

            # 1. read_image normalizes 16-bit PNG cleanly to uint8 0..255
            loaded = utils_mod.read_image(png_path)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.dtype, np.uint8)
            self.assertEqual(loaded.shape, (64, 256, 3))
            expected_ramp = np.arange(256, dtype=np.uint8)
            np.testing.assert_array_equal(loaded[32, :, 0], expected_ramp)
            np.testing.assert_array_equal(loaded[32, :, 1], expected_ramp)
            np.testing.assert_array_equal(loaded[32, :, 2], expected_ramp)

            # 2. apply_unsharp_mask preserves smooth monotonic 0..255 gradient without clamping to 255
            sharpened = proc_mod.apply_unsharp_mask(loaded, strength=0.25)
            self.assertEqual(sharpened.dtype, np.uint8)
            self.assertEqual(sharpened.shape, (64, 256, 3))
            row = sharpened[32, :, 0].astype(np.int32)
            self.assertLessEqual(int(row[0]), 1)
            self.assertGreaterEqual(int(row[-1]), 254)
            self.assertLessEqual(abs(int(row[128]) - 128), 2)
            self.assertTrue(np.all(np.diff(row) >= 0), "Gradient should remain monotonic")
            self.assertLessEqual(int(np.sum(row == 255)), 3, "Gradient must not clamp to 255")

            # 3. numpy_to_qpixmap produces accurate 8-bit RGB888 buffer for both normalized uint8
            #    AND when called directly with a raw uint16 array!
            for label, candidate in (("from_read_image", loaded), ("direct_uint16", grad16_bgr)):
                with self.subTest(source=label):
                    pixmap = utils_mod.numpy_to_qpixmap(candidate)
                    self.assertFalse(pixmap.isNull())
                    qimg = pixmap.toImage()
                    self.assertEqual(qimg.width(), 256)
                    self.assertEqual(qimg.height(), 64)
                    self.assertEqual(qimg.bytesPerLine(), 256 * 3)
                    self.assertEqual(qimg._raw_input_nbytes, 64 * 256 * 3)

                    roundtrip = utils_mod.qpixmap_to_numpy(pixmap)
                    self.assertIsNotNone(roundtrip)
                    self.assertEqual(roundtrip.dtype, np.uint8)
                    self.assertEqual(roundtrip.shape, (64, 256, 3))
                    np.testing.assert_array_equal(roundtrip[32, :, 0], expected_ramp)

    def test_16bit_grayscale_bgra_and_float_inputs_normalize_cleanly(self):
        utils_mod = importlib.import_module("gui_pyside.utils")

        ramp_16 = (np.arange(256, dtype=np.uint16) * np.uint16(257))[np.newaxis, :]
        gray16 = np.repeat(ramp_16, 16, axis=0)
        bgra16 = np.stack([gray16, gray16, gray16, np.full_like(gray16, 65535)], axis=2)

        with TemporaryDirectory() as tmp_dir:
            gray_path = os.path.join(tmp_dir, "gray16.png")
            bgra_path = os.path.join(tmp_dir, "bgra16.png")
            ok1, buf1 = cv2.imencode(".png", gray16)
            ok2, buf2 = cv2.imencode(".png", bgra16)
            self.assertTrue(ok1 and ok2)
            buf1.tofile(gray_path)
            buf2.tofile(bgra_path)

            loaded_gray = utils_mod.read_image(gray_path)
            loaded_bgra = utils_mod.read_image(bgra_path)
            expected = np.arange(256, dtype=np.uint8)

            self.assertEqual(loaded_gray.shape, (16, 256, 3))
            self.assertEqual(loaded_gray.dtype, np.uint8)
            np.testing.assert_array_equal(loaded_gray[8, :, 0], expected)

            self.assertEqual(loaded_bgra.shape, (16, 256, 3))
            self.assertEqual(loaded_bgra.dtype, np.uint8)
            np.testing.assert_array_equal(loaded_bgra[8, :, 0], expected)

        # Float [0.0, 1.0] array passed directly to numpy_to_qpixmap
        float_img = np.repeat(
            (np.linspace(0.0, 1.0, 256, dtype=np.float32))[np.newaxis, :, np.newaxis],
            16,
            axis=0,
        )
        float_bgr = np.repeat(float_img, 3, axis=2)
        pixmap = utils_mod.numpy_to_qpixmap(float_bgr)
        roundtrip = utils_mod.qpixmap_to_numpy(pixmap)
        np.testing.assert_array_equal(roundtrip[8, :, 0], np.arange(256, dtype=np.uint8))


class TestSysModulesIsolation(unittest.TestCase):
    def test_no_stub_modules_persist_outside_scoped_test_case(self):
        for leaked in ("torch", "PySide6", "realesrgan", "basicsr", "customtkinter"):
            self.assertNotIn(leaked, sys.modules)


if __name__ == "__main__":
    unittest.main()
