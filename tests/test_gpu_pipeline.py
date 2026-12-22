"""Tests for tiling, memory fallback, cancellation, feature capture and face background reuse.

There is no GPU or real torch here. ``_ReferenceUpsampler`` is a numpy transcription of the
upstream RealESRGANer enhance/tile logic and serves as the pixel reference for our tile loop.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import tempfile
import types
import unittest
import weakref
from typing import Any, List, Optional
from unittest.mock import patch

import cv2
import numpy as np

import test_gui_pyside_app as harness

GIB = 1024 ** 3


def setUpModule() -> None:
    harness.setUpModule()


def tearDownModule() -> None:
    harness.tearDownModule()


class _Array(np.ndarray):
    """numpy array with the few tensor methods the tile loop needs."""

    def cpu(self) -> "_Array":
        return self


def _zeros(shape: Any, dtype: Any = np.float32) -> _Array:
    return np.zeros(shape, dtype=dtype).view(_Array)


class _LocalModel:
    """Upscales and blurs, so pixels depend on their neighbours and tile borders matter."""

    def __init__(self, scale: int) -> None:
        self.scale = scale
        self.input_shapes: List[tuple] = []

    def __call__(self, batch: np.ndarray) -> _Array:
        self.input_shapes.append(batch.shape)
        if self.scale == 2 and (batch.shape[2] % 2 or batch.shape[3] % 2):
            raise RuntimeError("pixel_unshuffle needs even sizes")
        image = np.transpose(np.asarray(batch[0]), (1, 2, 0))
        image = cv2.blur(image, (41, 41), borderType=cv2.BORDER_REPLICATE)
        image = np.repeat(np.repeat(image, self.scale, 0), self.scale, 1)
        return np.transpose(image, (2, 0, 1))[None].astype(np.float32).view(_Array)


class _ReferenceUpsampler:
    def __init__(self, scale: int, model: Any, tile: int = 0) -> None:
        self.scale, self.model, self.tile_size, self.tile_pad = scale, model, tile, 10
        self.img: Any = None
        self.output: Any = None

    def tile_process(self) -> None:
        _, channel, height, width = self.img.shape
        self.output = _zeros((1, channel, height * self.scale, width * self.scale))
        for y in range(math.ceil(height / self.tile_size)):
            for x in range(math.ceil(width / self.tile_size)):
                x0, y0 = x * self.tile_size, y * self.tile_size
                x1 = min(x0 + self.tile_size, width)
                y1 = min(y0 + self.tile_size, height)
                px0, px1 = max(x0 - self.tile_pad, 0), min(x1 + self.tile_pad, width)
                py0, py1 = max(y0 - self.tile_pad, 0), min(y1 + self.tile_pad, height)
                out = self.model(self.img[:, :, py0:py1, px0:px1])
                s = self.scale
                ox, oy = (x0 - px0) * s, (y0 - py0) * s
                self.output[:, :, y0 * s:y1 * s, x0 * s:x1 * s] = out[
                    :, :, oy:oy + (y1 - y0) * s, ox:ox + (x1 - x0) * s
                ]

    def enhance(self, img: np.ndarray, outscale: Optional[int] = None):
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2RGB)
        pad = 2 if self.scale == 2 else 1
        rgb = np.pad(rgb, ((0, h % pad), (0, w % pad), (0, 0)), mode="reflect")
        self.img = np.transpose(rgb, (2, 0, 1))[None].view(_Array)
        if self.tile_size > 0:
            self.tile_process()
        else:
            self.output = self.model(self.img)
        out = np.asarray(self.output)[0, [2, 1, 0], : h * self.scale, : w * self.scale]
        out = np.transpose(np.clip(out, 0, 1), (1, 2, 0))
        return (out * 255.0).round().astype(np.uint8), "RGB"


def _photo(height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(3)
    return cv2.GaussianBlur(rng.integers(0, 256, (height, width, 3), np.uint8), (0, 0), 1.2)


class GpuPipelineTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.torch = sys.modules["torch"]
        zeros = patch.object(self.torch, "zeros", _zeros, create=True)
        zeros.start()
        self.addCleanup(zeros.stop)
        self.models = harness.models_mod
        self.processing = harness.processing_mod

    def tiled(self, scale: int, tile: int, model: Any = None) -> Any:
        class _Tiled(self.models.TileLoopMixin, _ReferenceUpsampler):
            pass

        return _Tiled(scale, model or _LocalModel(scale), tile)

    def manager(self, upsampler: Any, model: Any = None) -> Any:
        manager = self.models.ModelManager(self.torch.device("cpu"), "unused")
        manager.upsampler = upsampler
        manager.model = model
        return manager

    def cuda(self, free_gib: float, reserved_gib: float = 0.0, allocated_gib: float = 0.0):
        return patch.object(
            self.torch,
            "cuda",
            types.SimpleNamespace(
                is_available=lambda: True,
                empty_cache=lambda: None,
                mem_get_info=lambda: (int(free_gib * GIB), 24 * GIB),
                memory_reserved=lambda: int(reserved_gib * GIB),
                memory_allocated=lambda: int(allocated_gib * GIB),
            ),
        )


class TestTileLoop(GpuPipelineTestCase):
    def test_pixels_match_the_upstream_tile_loop(self) -> None:
        for scale, size, tile in (
            (4, (70, 101), 32), (4, (64, 64), 64), (4, (33, 90), 32),
            (2, (71, 99), 32), (2, (64, 50), 128),
        ):
            with self.subTest(scale=scale, size=size, tile=tile):
                img = _photo(*size)
                expected, _ = _ReferenceUpsampler(scale, _LocalModel(scale), tile).enhance(img)
                actual, _ = self.tiled(scale, tile).enhance(img)
                self.assertEqual(actual.shape, (size[0] * scale, size[1] * scale, 3))
                np.testing.assert_array_equal(actual, expected)

    def test_a_failing_tile_raises_instead_of_reusing_old_pixels(self) -> None:
        model = _LocalModel(4)
        calls: List[int] = []

        def _second_tile_fails(batch: np.ndarray) -> np.ndarray:
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("broken tile")
            return model(batch)

        with self.assertRaisesRegex(RuntimeError, "broken tile"):
            self.tiled(4, 32, _second_tile_fails).enhance(_photo(64, 64))

    def test_load_esrgan_uses_the_project_tile_loop(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "RealESRGAN_x4plus.pth"), "wb") as handle:
                handle.write(b"stub")
            manager = self.models.ModelManager(self.torch.device("cpu"), folder)
            manager.load_esrgan(4)
        self.assertIs(
            type(manager.upsampler).tile_process, self.models.TileLoopMixin.tile_process
        )
        self.assertEqual(manager.upsampler.tile_pad, 10)


class TestCancellation(GpuPipelineTestCase):
    def test_cancel_before_allocating_tiled_output(self) -> None:
        upsampler = self.tiled(4, 32)
        upsampler.img = np.zeros((1, 3, 32, 32), np.float32)
        upsampler.cancel_check = lambda: True
        with patch.object(self.torch, "zeros") as allocate:
            with self.assertRaises(self.processing.UserCancelledError):
                upsampler.tile_process()
        allocate.assert_not_called()

    def test_cancel_stops_before_the_next_tile(self) -> None:
        model = _LocalModel(4)
        manager = self.manager(self.tiled(4, 0, model))
        with self.assertRaises(self.processing.UserCancelledError):
            manager.enhance(
                _photo(96, 96), 4, 32, cancel_check=lambda: len(model.input_shapes) >= 2
            )
        self.assertEqual(len(model.input_shapes), 2)
        self.assertIsNone(manager.upsampler.img)
        self.assertIsNone(manager.upsampler.output)

    def test_cancel_stops_between_network_blocks_without_tiles(self) -> None:
        ran: List[int] = []

        class _Block:
            def __init__(self, index: int) -> None:
                self.index = index
                self.hooks: List[Any] = []

            def register_forward_pre_hook(self, hook: Any) -> Any:
                self.hooks.append(hook)
                return types.SimpleNamespace(remove=lambda: self.hooks.remove(hook))

            def run(self) -> None:
                for hook in list(self.hooks):
                    hook(self, ())
                ran.append(self.index)

        blocks = [_Block(i) for i in range(5)]

        class _Upsampler:
            def enhance(self, img: np.ndarray, outscale: int = 4):
                for block in blocks:
                    block.run()
                return img, None

        manager = self.manager(_Upsampler(), types.SimpleNamespace(body=blocks))
        with self.assertRaises(self.processing.UserCancelledError):
            manager.enhance(_photo(8, 8), 4, 0, cancel_check=lambda: len(ran) >= 3)
        self.assertEqual(ran, [0, 1, 2])
        self.assertTrue(all(not block.hooks for block in blocks))
        manager.enhance(_photo(8, 8), 4, 0)
        self.assertEqual(len(ran), 8)

    def test_tile_progress_reaches_the_status_text(self) -> None:
        manager = self.manager(self.tiled(4, 0))
        updates: List[tuple] = []
        settings = {"scale": 4, "texture_boost": 0.0}
        with patch.object(harness.workers_mod, "auto_tile_size", return_value=32):
            harness.workers_mod._run_restoration_pipeline(
                manager, _photo(64, 64), settings,
                on_progress=lambda value, text: updates.append((value, text)),
            )
        tiles = [(value, text) for value, text in updates if "tile" in text]
        self.assertEqual(len(tiles), 4)
        self.assertTrue(tiles[-1][1].endswith("tile 4/4"))
        values = [value for value, _ in updates]
        self.assertEqual(values, sorted(values))


class _LimitedUpsampler:
    """Runs out of memory above a tile limit; tile 0 means the whole image."""

    scale = 4

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.tiles: List[int] = []

    def enhance(self, img: np.ndarray, outscale: int = 4):
        self.tiles.append(self.tile_size)
        if (self.tile_size or max(img.shape[:2])) > self.limit:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return np.zeros((8, 8, 3), np.uint8), None


class TestOutOfMemoryFallback(GpuPipelineTestCase):
    def test_cancellation_wins_over_retry_and_minimum_tile_error(self) -> None:
        for tile in (0, 128):
            with self.subTest(tile=tile):
                upsampler = _LimitedUpsampler(limit=10)
                with self.assertRaises(self.processing.UserCancelledError):
                    self.manager(upsampler).enhance(
                        _photo(300, 300), 4, tile, cancel_check=lambda: bool(upsampler.tiles)
                    )
                self.assertEqual(upsampler.tiles, [tile])

    def test_smaller_tiles_are_tried_until_one_fits(self) -> None:
        upsampler = _LimitedUpsampler(limit=256)
        manager = self.manager(upsampler)
        with self.assertLogs(self.models.logger, "WARNING"):
            manager.enhance(np.zeros((700, 500, 3), np.uint8), 4, 0)
        self.assertEqual(upsampler.tiles, [0, 600, 400, 256])
        self.assertEqual(manager.last_tile_size, 256)

    def test_clear_error_when_even_the_smallest_tile_does_not_fit(self) -> None:
        upsampler = _LimitedUpsampler(limit=10)
        with self.assertLogs(self.models.logger, "WARNING"):
            with self.assertRaisesRegex(RuntimeError, "[Nn]ot enough memory"):
                self.manager(upsampler).enhance(np.zeros((300, 300, 3), np.uint8), 4, 256)
        self.assertEqual(upsampler.tiles, [256, 192, 128])

    def test_memory_is_released_before_the_retry(self) -> None:
        class _Buffer:
            pass

        cleared: List[int] = []
        state: dict = {"freed": None, "cleared": None}

        class _FailsOnce:
            buffer_ref: Any = None

            def enhance(self, img: np.ndarray, outscale: int = 4):
                if self.buffer_ref is None:
                    self.img = self.output = local = _Buffer()
                    self.buffer_ref = weakref.ref(local)
                    raise RuntimeError("CUDA out of memory")
                state.update(freed=self.buffer_ref() is None, cleared=len(cleared))
                return img, None

        with self.cuda(free_gib=8), self.assertLogs(self.models.logger, "WARNING"):
            self.torch.cuda.empty_cache = lambda: cleared.append(1)
            self.manager(_FailsOnce()).enhance(np.zeros((300, 300, 3), np.uint8), 4, 0)
        self.assertEqual(state, {"freed": True, "cleared": 1})

    def test_other_errors_are_not_retried(self) -> None:
        class _Broken:
            calls = 0

            def enhance(self, img: np.ndarray, outscale: int = 4):
                self.calls += 1
                raise RuntimeError("shape mismatch")

        broken = _Broken()
        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            self.manager(broken).enhance(np.zeros((300, 300, 3), np.uint8), 4, 0)
        self.assertEqual(broken.calls, 1)


class TestAutoTileSize(GpuPipelineTestCase):
    def tile(self, height: int, width: int, scale: int = 4, **memory: float) -> int:
        with self.cuda(**memory):
            return self.processing.auto_tile_size(height, width, scale)

    def test_large_images_are_tiled_and_small_ones_are_not(self) -> None:
        self.assertEqual(self.tile(512, 512, free_gib=8), 0)
        self.assertGreater(self.tile(2000, 2000, free_gib=8), 0)
        self.assertGreater(self.tile(3600, 3600, free_gib=24), 0)

    def test_chosen_work_fits_the_free_memory(self) -> None:
        # Two 64-channel float32 maps at output size are alive together: 512 bytes per pixel.
        for free in (2, 4, 6, 8, 12, 24):
            for side in (300, 600, 1000, 1500, 4000):
                for scale in (2, 4):
                    tile = self.tile(side, side, scale, free_gib=free)
                    worked = min(side, tile + 20) if tile else side
                    with self.subTest(free=free, side=side, scale=scale, tile=tile):
                        self.assertLess((worked * scale) ** 2 * 512, free * GIB)

    def test_more_memory_never_gives_smaller_tiles(self) -> None:
        tiles = [self.tile(4000, 4000, free_gib=free) for free in (1, 2, 4, 8, 16, 24)]
        self.assertEqual(tiles, sorted(tiles))
        self.assertGreaterEqual(tiles[0], 128)

    def test_cached_pytorch_memory_counts_as_free(self) -> None:
        first = self.tile(2000, 2000, free_gib=8)
        later = self.tile(2000, 2000, free_gib=2, reserved_gib=6.5, allocated_gib=0.5)
        self.assertEqual(first, later)

    def test_memory_query_failure_still_returns_a_tile(self) -> None:
        def _fail() -> tuple:
            raise RuntimeError("no driver")

        with self.cuda(free_gib=8):
            self.torch.cuda.mem_get_info = _fail
            self.assertGreater(self.processing.auto_tile_size(3000, 3000, 4), 0)


class _CountingTensor:
    ndim = 4

    def __init__(self, shape: tuple, log: List[tuple]) -> None:
        self.shape = shape
        self.log = log

    def __getitem__(self, key: tuple) -> "_CountingTensor":
        sizes = tuple(len(range(*part.indices(n))) for part, n in zip(key, self.shape))
        return _CountingTensor(sizes + self.shape[len(sizes):], self.log)

    def detach(self) -> "_CountingTensor":
        return self

    def cpu(self) -> "_CountingTensor":
        self.log.append(self.shape)
        return self


class _HookedLayer:
    def __init__(self) -> None:
        self.hooks: List[Any] = []

    def register_forward_hook(self, hook: Any) -> Any:
        self.hooks.append(hook)
        return types.SimpleNamespace(remove=lambda: self.hooks.remove(hook))


class TestFeatureCapture(GpuPipelineTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.copies: List[tuple] = []
        self.layers = [_HookedLayer() for _ in range(20)]
        layers, copies = self.layers, self.copies
        for target, name, value in (
            (self.torch.nn, "Conv2d", _HookedLayer),
            (self.torch, "is_tensor", lambda x: isinstance(x, _CountingTensor)),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        class _Upsampler:
            scale = 4

            def enhance(self, img: np.ndarray, outscale: int = 4):
                for layer in layers:
                    for hook in list(layer.hooks):
                        hook(layer, (), _CountingTensor((1, 64, 32, 32), copies))
                return cv2.resize(img, None, fx=4, fy=4), None

        model = types.SimpleNamespace(
            named_modules=lambda: [(f"conv{i}", layer) for i, layer in enumerate(layers)]
        )
        self.capture_manager = self.manager(_Upsampler(), model)

    def test_only_the_exported_channels_of_six_maps_are_copied(self) -> None:
        self.capture_manager.enhance(_photo(8, 8), 4, 0, capture_features=True)
        self.assertEqual(self.copies, [(1, 16, 32, 32)] * 6)
        self.assertEqual(
            [name for name, _ in self.capture_manager.feature_maps],
            [f"conv{i}" for i in range(6)],
        )
        self.assertTrue(all(not layer.hooks for layer in self.layers))

    def test_retry_after_out_of_memory_captures_only_the_successful_run(self) -> None:
        upsampler, copies = self.capture_manager.upsampler, self.copies
        real_enhance, calls = upsampler.enhance, []

        def _fail_after_three_layers(img: np.ndarray, outscale: int = 4):
            calls.append(1)
            if len(calls) > 1:
                return real_enhance(img, outscale)
            for layer in self.layers[:3]:
                for hook in list(layer.hooks):
                    hook(layer, (), _CountingTensor((1, 64, 99, 99), copies))
            raise RuntimeError("CUDA out of memory")

        upsampler.enhance = _fail_after_three_layers
        with self.assertLogs(self.models.logger, "WARNING"):
            self.capture_manager.enhance(_photo(150, 150), 4, 0, capture_features=True)
        shapes = [tensor.shape for _, tensor in self.capture_manager.feature_maps]
        self.assertEqual(shapes, [(1, 16, 32, 32)] * 6)

    def test_nothing_is_copied_unless_requested(self) -> None:
        self.capture_manager.enhance(_photo(8, 8), 4, 0)
        self.assertEqual(self.copies, [])

    def test_single_runs_capture_and_batches_do_not(self) -> None:
        workers = harness.workers_mod
        settings = {"scale": 4, "texture_boost": 0.0}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "p.png")
            harness.utils_mod.save_image(path, _photo(8, 8))
            workers.BatchWorker(self.capture_manager, [path], settings, folder).run()
            self.assertEqual(self.copies, [])
            workers.ProcessWorker(
                self.capture_manager, _photo(8, 8), path, None, settings, folder
            ).run()
        self.assertEqual(len(self.copies), 6)


class TestFaceBackground(GpuPipelineTestCase):
    def test_face_enhancement_reuses_the_finished_upscale(self) -> None:
        """The fake follows GFPGANer.enhance, which upscales the background itself."""

        class _FakeGFPGANer:
            def __init__(self, bg_upsampler: Any = None, upscale: int = 2, **_kw: Any) -> None:
                self.bg_upsampler = bg_upsampler
                self.upscale = upscale

            def enhance(self, img: np.ndarray, **_kwargs: Any):
                pasted = self.bg_upsampler.enhance(img, outscale=self.upscale)[0]
                if not faces:
                    return [], [], pasted
                pasted[:4, :4] = 255
                return faces, faces, pasted

        faces: List[Any] = ["face"]

        model = _LocalModel(4)
        manager = self.manager(self.tiled(4, 0, model))
        img = _photo(24, 24)
        settings = {
            "scale": 4, "face_enhance": True, "face_blend": 0.5, "texture_boost": 0.0,
        }
        plain, _ = _ReferenceUpsampler(4, _LocalModel(4)).enhance(img)
        captured: List[tuple] = []
        real_blend = harness.workers_mod.blend_images

        def _spy(face: np.ndarray, base: np.ndarray, alpha: float) -> np.ndarray:
            captured.append((face.copy(), base.copy()))
            return real_blend(face, base, alpha)

        with tempfile.TemporaryDirectory() as folder:
            weights = os.path.join(folder, "GFPGANv1.3.pth")
            with open(weights, "wb") as handle:
                handle.write(b"stub")
            with patch.object(self.models, "GFPGANer", _FakeGFPGANer), patch.dict(
                os.environ, {"GFPGAN_MODEL_PATH": weights}
            ), patch.object(harness.workers_mod, "blend_images", side_effect=_spy):
                _, _, used = harness.workers_mod._run_restoration_pipeline(
                    manager, img, settings, report=(found := {})
                )
                faces.clear()
                harness.workers_mod._run_restoration_pipeline(
                    manager, img, settings, report=(not_found := {})
                )
        self.assertTrue(used)
        self.assertTrue(found["face_enhance_applied"])
        self.assertFalse(not_found["face_enhance_applied"])
        self.assertEqual(not_found["warnings"], [])
        self.assertEqual(len(model.input_shapes), 2)  # one upscale per run
        face, base = captured[0]
        np.testing.assert_array_equal(base, plain)
        np.testing.assert_array_equal(face[4:], plain[4:])
        self.assertTrue(np.all(face[:4, :4] == 255))


class TestRunLog(GpuPipelineTestCase):
    def test_run_log_records_the_tile_size_really_used(self) -> None:
        upsampler = _LimitedUpsampler(limit=128)
        upsampler.enhance = _resize_after(upsampler.enhance)
        manager = self.manager(upsampler)
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            stack.enter_context(self.assertLogs(self.models.logger, "WARNING"))
            worker = harness.workers_mod.ProcessWorker(
                manager, _photo(150, 150), os.path.join(folder, "p.png"), None,
                {"scale": 4, "texture_boost": 0.0}, folder,
            )
            worker.run()
            with open(os.path.join(worker.run_dir, "run_log.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["tile_size"], 128)


def _resize_after(enhance: Any) -> Any:
    def _run(img: np.ndarray, outscale: int = 4):
        enhance(img, outscale)
        return cv2.resize(img, None, fx=outscale, fy=outscale), None

    return _run


if __name__ == "__main__":
    unittest.main()
