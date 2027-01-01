"""NumPy pixel operations for the ViGraph table model's uint8 inputs."""

from functools import lru_cache

import numpy as np

# Keep the layout provider's existing import path.
from ._pixels import resize_linear as resize_linear


def bgr_to_gray(bgr):
    """Use the 0.2.2 table model's rounded 15-bit BGR luminance."""
    b, g, r = bgr.transpose(2, 0, 1)
    weighted = np.multiply(g, 19235, dtype=np.uint32)
    weighted += np.multiply(b, 3735, dtype=np.uint32)
    weighted += np.multiply(r, 9798, dtype=np.uint32)
    return ((weighted + 16384) >> 15).astype(np.uint8)


@lru_cache(maxsize=128)
def _area_axis(source, target):
    scale = source / target
    left = np.arange(target) * scale
    right = np.minimum((np.arange(target) + 1) * scale, source)
    first = np.floor(left).astype(np.intp)
    taps = []
    for offset in range(int(np.ceil(scale)) + 1):
        index = first + offset
        overlap = np.minimum(right, index + 1) - np.maximum(left, index)
        # The reference area filter ignores boundary slivers up to 0.001 pixel.
        weight = np.where(overlap > 0.001, overlap / (right - left), 0).astype(np.float32)
        if weight.any():
            taps.append((np.minimum(index, source - 1), weight))
    return taps


def resize_area(gray, size):
    """Downsample a grayscale crop by the area covered by each output pixel."""
    height, width = gray.shape
    new_width, new_height = size
    if size == (width, height):
        return gray
    if width % new_width == 0 and height % new_height == 0:
        sx, sy = width // new_width, height // new_height
        tiles = gray.reshape(new_height, sy, new_width, sx)
        sums = tiles.sum(axis=(1, 3), dtype=np.int64)
        if sx == sy == 2:
            return ((sums + 2) // 4).astype(np.uint8)
        return np.rint(sums.astype(np.float32) * np.float32(1 / (sx * sy))).astype(np.uint8)

    rows = np.zeros((height, new_width), dtype=np.float32)
    for index, weight in _area_axis(width, new_width):
        rows += gray[:, index] * weight
    out = np.zeros((new_height, new_width), dtype=np.float32)
    for index, weight in _area_axis(height, new_height):
        out += rows[index] * weight[:, None]
    return np.rint(out).clip(0, 255).astype(np.uint8)
