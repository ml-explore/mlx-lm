# Copyright © 2026 Apple Inc.

"""Image processor of Qwen4 MoE and Qwen3.8-Flash-Next."""

import math
from dataclasses import dataclass
from typing import ClassVar, Sequence

import mlx.core as mx
import numpy as np

__all__ = [
    "IMAGE_PAD",
    "Processor",
    "smart_resize",
]

IMAGE_PAD = "<|image_pad|>"


def smart_resize(
    height: int, width: int, *, factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """Qwen2-VL resize: sides a multiple of factor, area within the pixel bounds."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("The aspect ratio of the image must be at most 200.")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


@dataclass(frozen=True)
class Processor:
    image_token: ClassVar[str] = IMAGE_PAD

    patch_size: int = 16
    merge_size: int = 2
    min_pixels: int = 65536
    max_pixels: int = 16777216
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)

    @classmethod
    def from_config(cls, config: dict) -> "Processor":
        vision = config.get("vision_config")
        if not vision:
            raise ValueError("The model config has no vision_config.")
        # The other settings are in preprocessor_config.json; the defaults match it.
        return cls(
            patch_size=vision.get("patch_size", cls.patch_size),
            merge_size=vision.get("spatial_merge_size", cls.merge_size),
        )

    def preprocess_image(self, image: np.ndarray) -> tuple[mx.array, int]:
        """The pixel values (3, H, W) and the number of image tokens."""
        from PIL import Image

        assert image.ndim == 3 and image.shape[-1] == 3, "Images must be (H, W, 3)."
        assert image.dtype == np.uint8, "Images must be uint8."
        factor = self.patch_size * self.merge_size
        height, width = smart_resize(
            image.shape[0],
            image.shape[1],
            factor=factor,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        image = Image.fromarray(image).resize(
            (width, height), resample=Image.Resampling.BICUBIC
        )
        x = np.asarray(image, dtype=np.float32) / 255.0
        mean = np.array(self.image_mean, dtype=np.float32)
        std = np.array(self.image_std, dtype=np.float32)
        x = (x - mean) / std
        return mx.array(x.transpose(2, 0, 1)), (height // factor) * (width // factor)

    def __call__(
        self, text: str, *, images: Sequence[np.ndarray]
    ) -> tuple[str, dict[str, list[mx.array]]]:
        """Expand each <|image_pad|> to the tokens of its image."""
        parts = text.split(IMAGE_PAD)
        if len(parts) - 1 != len(images):
            raise ValueError(
                f"The text has {len(parts) - 1} {IMAGE_PAD} for {len(images)} images."
            )
        pixel_values = []
        expanded = [parts[0]]
        for image, part in zip(images, parts[1:], strict=True):
            pixels, num_tokens = self.preprocess_image(image)
            expanded += [IMAGE_PAD * num_tokens, part]
            pixel_values.append(pixels)
        return "".join(expanded), {"pixel_values": pixel_values}
