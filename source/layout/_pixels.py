"""Shared fixed-point image resampling for OCR and table inputs."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=128)
def _linear_axis(source, target, horizontal):
    # Sample at pixel centres. At the horizontal border the training resizer
    # uses one pixel with full weight. Vertically it replicates the edge row.
    coord = ((np.arange(target) + 0.5) * (source / target) - 0.5).astype(np.float32)
    low = np.floor(coord).astype(np.intp)
    fraction = coord - low
    if horizontal:
        fraction = np.where((low < 0) | (low >= source - 1), 0, fraction)
    weight = np.rint(2048 * fraction).astype(np.int32)
    return low.clip(0, source - 1), (low + 1).clip(0, source - 1), weight


def resize_linear(image, size):
    """Bilinear uint8 resize with the models' fixed-point rounding."""
    height, width = image.shape[:2]
    new_width, new_height = size
    if size == (width, height):
        return image
    if image.ndim == 3:
        return np.stack(
            [resize_linear(plane, size) for plane in image.transpose(2, 0, 1)], axis=-1
        )
    x0, x1, wx = _linear_axis(width, new_width, True)
    y0, y1, wy = _linear_axis(height, new_height, False)
    row = (image[:, x0] * (2048 - wx) + image[:, x1] * wx) >> 4
    top = (row[y0] * (2048 - wy[:, None])) >> 16
    bottom = (row[y1] * wy[:, None]) >> 16
    return ((top + bottom + 2) >> 2).astype(np.uint8)
