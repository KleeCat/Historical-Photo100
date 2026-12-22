"""模型加载和管理。

封装 RealESRGAN、GFPGAN、划痕修复、纹理生成等模型的加载与缓存。
"""
import logging
import math
import os
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

from .processing import (
    ScratchUNet, clean_state_dict, load_scratch_model,
    apply_scratch_repair, suppress_edge_ringing, blend_with_lr,
    apply_unsharp_mask, apply_film_grain, blend_images,
    auto_tile_size, next_smaller_tile, UserCancelledError,
    FEATURE_GRID_CHANNELS, TILE_PAD,
    SCRATCH_MODEL_PATH, SCRATCH_MASK_THRESHOLD, SCRATCH_INPAINT_RADIUS,
    TEXTURE_ENABLED, TEXTURE_MODEL_ID, TEXTURE_PROMPT,
    TEXTURE_STRENGTH, TEXTURE_GUIDANCE, TEXTURE_STEPS,
)

logger = logging.getLogger(__name__)

# Optional imports
try:
    from gfpgan import GFPGANer
except ImportError:
    GFPGANer = None
    logger.warning("gfpgan not installed, face enhancement unavailable.")

try:
    from diffusers import StableDiffusionImg2ImgPipeline
except ImportError:
    StableDiffusionImg2ImgPipeline = None

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None


class TileLoopMixin:
    """替换 RealESRGANer 的分块循环，切块与拼接算法保持一致。

    与上游的区别：单块失败会抛出异常（上游只打印错误并继续），块间可以取消并汇报进度，
    拼接结果放在内存而不是显存。
    """

    cancel_check: Optional[Callable[[], bool]] = None
    on_tile: Optional[Callable[[int, int], None]] = None

    def tile_process(self) -> None:
        if self.cancel_check is not None and self.cancel_check():
            raise UserCancelledError("Cancelled")
        batch, channel, height, width = self.img.shape
        scale, tile, pad = self.scale, self.tile_size, self.tile_pad
        self.output = torch.zeros(
            (batch, channel, height * scale, width * scale), dtype=self.img.dtype
        )
        tiles_x = math.ceil(width / tile)
        tiles_y = math.ceil(height / tile)
        for index in range(tiles_x * tiles_y):
            if self.cancel_check is not None and self.cancel_check():
                raise UserCancelledError("Cancelled")
            row, col = divmod(index, tiles_x)
            x0, y0 = col * tile, row * tile
            x1, y1 = min(x0 + tile, width), min(y0 + tile, height)
            pad_x0, pad_y0 = max(x0 - pad, 0), max(y0 - pad, 0)
            pad_x1, pad_y1 = min(x1 + pad, width), min(y1 + pad, height)
            with torch.no_grad():
                result = self.model(self.img[:, :, pad_y0:pad_y1, pad_x0:pad_x1])
            left, top = (x0 - pad_x0) * scale, (y0 - pad_y0) * scale
            self.output[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] = result[
                :, :,
                top:top + (y1 - y0) * scale,
                left:left + (x1 - x0) * scale,
            ].cpu()
            if self.on_tile is not None:
                self.on_tile(index + 1, tiles_x * tiles_y)


class TiledRealESRGANer(TileLoopMixin, RealESRGANer):
    """使用项目自有分块循环的 RealESRGANer。"""


class _FinishedBackground:
    """把已完成的超分结果交给 GFPGAN 作为背景，避免整图重复超分。"""

    def __init__(self) -> None:
        self.image: Optional[np.ndarray] = None

    def enhance(self, img: np.ndarray, outscale: Optional[float] = None) -> Tuple[np.ndarray, None]:
        if self.image is None:
            raise RuntimeError("Background image not set")
        return self.image.copy(), None


def _is_out_of_memory(error: Exception) -> bool:
    text = str(error).lower()
    return isinstance(error, RuntimeError) and (
        "out of memory" in text or "not enough memory" in text
    )


class ModelManager:
    """管理所有 AI 模型的加载和缓存。"""

    def __init__(self, device: torch.device, model_folder: str) -> None:
        self.device = device
        self.model_folder = model_folder
        self.model: Optional[RRDBNet] = None
        self.upsampler: Optional[RealESRGANer] = None
        self.last_tile_size = 0
        self._face_background = _FinishedBackground()
        self.face_enhancer = None
        self.face_enhancer_scale: Optional[int] = None
        self.scratch_model: Optional[nn.Module] = None
        self.texture_pipe = None
        self.hook_handles: list = []
        self.feature_maps: List[Tuple[str, torch.Tensor]] = []
        self.max_feature_maps = 6
        self._face_cascade = None
        self._model_lock = threading.Lock()
        self._state_lock = threading.Lock()

    # --- Feature hooks ---

    def clear_feature_hooks(self) -> None:
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []

    def register_feature_hooks(self) -> None:
        """Register forward hooks on Conv2d layers to capture the first few feature maps."""
        self.clear_feature_hooks()
        with self._state_lock:
            self.feature_maps = []

        def make_hook(name):
            def hook(module, input, output):
                if len(self.feature_maps) >= self.max_feature_maps:
                    return
                tensor = output
                if isinstance(tensor, (tuple, list)):
                    if not tensor:
                        return
                    tensor = tensor[0]
                if not torch.is_tensor(tensor):
                    return
                if tensor.ndim != 4:
                    return
                _, _, h, w = tensor.shape
                if h < 16 or w < 16 or h > 1024 or w > 1024:
                    return
                # The exported grid only shows the first channels of the first image.
                exported = tensor[:1, :FEATURE_GRID_CHANNELS].detach().cpu()
                with self._state_lock:
                    self.feature_maps.append((name, exported))
            return hook

        if self.model is not None:
            for name, module in self.model.named_modules():
                if isinstance(module, torch.nn.Conv2d):
                    self.hook_handles.append(
                        module.register_forward_hook(make_hook(name))
                    )

    # --- ESRGAN ---

    def load_esrgan(self, scale: int) -> None:
        """加载 RealESRGAN 模型。加载失败时保留当前已加载的模型。"""
        with self._model_lock:
            model_name = "RealESRGAN_x2plus.pth" if scale == 2 else "RealESRGAN_x4plus.pth"
            full_path = os.path.join(self.model_folder, model_name)
            if not os.path.exists(full_path):
                raise FileNotFoundError(
                    f"Model file not found: {model_name}\n"
                    f"Please download it to: {self.model_folder}"
                )

            model = RRDBNet(
                num_in_ch=3, num_out_ch=3, num_feat=64,
                num_block=23, num_grow_ch=32, scale=scale,
            )
            upsampler = TiledRealESRGANer(
                scale=scale, model_path=full_path, model=model,
                tile=0, tile_pad=TILE_PAD, pre_pad=0, half=False, device=self.device,
            )
            upsampler.tile_size = 0
            upsampler.tile = 0

            self.clear_feature_hooks()
            self.model = model
            self.upsampler = upsampler
            self.face_enhancer = None
            self.face_enhancer_scale = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- Face enhancement ---

    def load_face_enhancer(self, scale: int) -> None:
        """加载 GFPGAN 人脸增强模型。"""
        if GFPGANer is None:
            raise ImportError("gfpgan not installed")
        _gfpgan_default = os.path.join(
            os.path.expanduser("~"), ".cache", "gfpgan", "GFPGANv1.3.pth"
        )
        gfpgan_path = os.environ.get("GFPGAN_MODEL_PATH", _gfpgan_default)
        if not os.path.isfile(gfpgan_path):
            raise FileNotFoundError(
                f"GFPGAN model not found: {gfpgan_path}\n"
                "Please download GFPGANv1.3.pth manually or set GFPGAN_MODEL_PATH."
            )
        self.face_enhancer = GFPGANer(
            model_path=gfpgan_path, upscale=scale, arch="clean",
            channel_multiplier=2, bg_upsampler=self._face_background,
        )
        self.face_enhancer_scale = scale

    def enhance_faces(
        self, img: np.ndarray, background: np.ndarray
    ) -> Tuple[Optional[np.ndarray], bool]:
        """增强人脸并贴回 *background*（同一张图已完成的超分结果）。

        Returns:
            (贴回人脸后的整图, 是否检测到人脸)
        """
        self._face_background.image = background
        try:
            _, faces, output = self.face_enhancer.enhance(
                img, has_aligned=False, only_center_face=False, paste_back=True,
            )
        finally:
            self._face_background.image = None
        return output, bool(faces)

    # --- Scratch repair ---

    def load_scratch_model_if_needed(self) -> None:
        if self.scratch_model is None and SCRATCH_MODEL_PATH:
            self.scratch_model = load_scratch_model(SCRATCH_MODEL_PATH, self.device)

    # --- Texture generation ---

    def get_texture_pipeline(self):
        if not TEXTURE_ENABLED or not TEXTURE_MODEL_ID:
            return None
        if StableDiffusionImg2ImgPipeline is None:
            raise RuntimeError(
                "diffusers not installed. Run: pip install diffusers transformers accelerate"
            )
        if self.texture_pipe is None:
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self.texture_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                TEXTURE_MODEL_ID, torch_dtype=dtype
            )
            self.texture_pipe.to(self.device)
            if self.device.type == "cuda":
                self.texture_pipe.enable_attention_slicing()
        return self.texture_pipe

    def apply_texture_generation(
        self, bgr_img: np.ndarray, cancel_check=None
    ) -> np.ndarray:
        if cancel_check and cancel_check():
            raise UserCancelledError("Cancelled")
        pipe = self.get_texture_pipeline()
        if pipe is None:
            return bgr_img
        if PILImage is None:
            raise RuntimeError("Pillow not installed")
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        init_image = PILImage.fromarray(rgb_img)
        result = pipe(
            prompt=TEXTURE_PROMPT, image=init_image,
            strength=TEXTURE_STRENGTH, guidance_scale=TEXTURE_GUIDANCE,
            num_inference_steps=TEXTURE_STEPS,
        ).images[0]
        if cancel_check and cancel_check():
            raise UserCancelledError("Cancelled")
        return cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)

    # --- Face detection ---

    def detect_faces(self, gray_img: np.ndarray) -> bool:
        if self._face_cascade is None:
            cascade_path = os.path.join(
                cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
            )
            if not os.path.exists(cascade_path):
                return False
            self._face_cascade = cv2.CascadeClassifier(cascade_path)
            if self._face_cascade.empty():
                self._face_cascade = None
                return False
        faces = self._face_cascade.detectMultiScale(
            gray_img, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
        )
        return len(faces) > 0

    # --- Enhance (single image) ---

    def enhance(
        self,
        img: np.ndarray,
        scale: int,
        tile: Optional[int] = 0,
        cancel_check: Optional[Callable[[], bool]] = None,
        on_tile: Optional[Callable[[int, int], None]] = None,
        capture_features: bool = False,
    ) -> Tuple[np.ndarray, Any]:
        """Run RealESRGAN enhancement, with smaller tiles after running out of memory."""
        tile_val = 0 if tile is None else max(0, int(tile))
        with self._model_lock:
            if self.upsampler is None:
                raise RuntimeError("Model not loaded")
            upsampler, model = self.upsampler, self.model
        block_hooks = self._add_cancel_hooks(model, cancel_check)
        upsampler.cancel_check = cancel_check
        upsampler.on_tile = on_tile
        try:
            while True:
                if cancel_check is not None and cancel_check():
                    raise UserCancelledError("Cancelled")
                upsampler.tile_size = tile_val
                upsampler.tile = tile_val
                self.last_tile_size = tile_val
                if capture_features:
                    self.register_feature_hooks()
                try:
                    return upsampler.enhance(img, outscale=scale)
                except Exception as e:
                    if not _is_out_of_memory(e):
                        raise
                    reason = str(e)
                # Leaving the except block first drops the traceback, which keeps tensors alive.
                self._release_buffers(upsampler, empty_cache=True)
                if cancel_check is not None and cancel_check():
                    raise UserCancelledError("Cancelled")
                smaller = next_smaller_tile(tile_val, img.shape[0], img.shape[1])
                if smaller is None:
                    raise RuntimeError(f"Not enough memory for this image: {reason}")
                logger.warning(
                    "Out of memory with tile size %d, retrying with %d", tile_val, smaller
                )
                tile_val = smaller
        finally:
            for handle in block_hooks:
                handle.remove()
            self.clear_feature_hooks()
            upsampler.cancel_check = None
            upsampler.on_tile = None
            self._release_buffers(upsampler)

    @staticmethod
    def _add_cancel_hooks(
        model: Any, cancel_check: Optional[Callable[[], bool]]
    ) -> List[Any]:
        """Check for cancellation before every network block.

        Mostly helps on the CPU: CUDA queues blocks ahead of time, so there the check
        between tiles is what takes effect.
        """
        if cancel_check is None:
            return []

        def _check(_module: Any, _inputs: Any) -> None:
            if cancel_check():
                raise UserCancelledError("Cancelled")

        blocks = getattr(model, "body", None)
        return [b.register_forward_pre_hook(_check) for b in (blocks if blocks is not None else ())]

    @staticmethod
    def _release_buffers(upsampler: Any, empty_cache: bool = False) -> None:
        """Drop the input and output tensors that RealESRGANer keeps after a run."""
        upsampler.img = None
        upsampler.output = None
        if empty_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Cleanup ---

    def cleanup(self) -> None:
        self.clear_feature_hooks()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
