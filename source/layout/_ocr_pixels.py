"""ViGraph's binary 2x2 dilation and 8-connected foreground components."""

import ctypes as ct

import numpy as np


def dilate(mask):
    # The default anchor for a 2x2 kernel is (1, 1).
    horizontal = mask.copy()
    horizontal[:, 1:] |= mask[:, :-1]
    result = horizontal.copy()
    result[1:] |= horizontal[:-1]
    return result


def native_components(lib):
    fn = lib.vg_ocr_components
    u8 = np.ctypeslib.ndpointer(np.uint8, ndim=2, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(np.int32, ndim=2, flags="C_CONTIGUOUS")
    fn.argtypes = [u8, ct.c_int, ct.c_int, i32, i32]
    fn.restype = ct.c_int

    def components(mask):
        h, w = mask.shape
        if not h or not w or h * w > 2**31 - 3:
            raise ValueError("Invalid OCR mask dimensions")
        labels = np.empty((h, w), np.int32)
        stats = np.empty((((w + 1) // 2) * ((h + 1) // 2) + 1, 5), np.int32)
        n = fn(np.ascontiguousarray(mask, dtype=np.uint8), w, h, labels, stats)
        if n < 1:
            raise MemoryError("Unable to label OCR mask")
        return labels, stats[:n]

    return components


def components(mask):
    """Portable implementation. Only the foreground statistics are consumed."""
    h, w = mask.shape
    # Label horizontal runs. Two runs on consecutive rows touch if the
    # later start overlaps the opposite run or the pixel just beyond it.
    delta = np.diff(mask.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    y, x = np.nonzero(delta == 1)
    end = np.nonzero(delta == -1)[1]
    runs = np.cumsum(delta[:, :-1] == 1, dtype=np.int32).reshape(h, w)
    del delta
    runs[mask == 0] = 0
    ids = np.arange(len(x) + 1, dtype=np.int32)
    parent = ids.copy()
    for dy in (-1, 1):
        valid = (y + dy >= 0) & (y + dy < h)
        row = y[valid] + dy
        col = x[valid]
        # Checking either side of a start also covers diagonal contact.
        for dx in (0, -1):
            a = ids[1:][valid]
            b = runs[row, np.maximum(col + dx, 0)]
            linked = b != 0
            a, b = parent[a[linked]], parent[b[linked]]
            while np.any(a != b):
                np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
                while np.any(parent[parent] != parent):
                    parent = parent[parent]
                a, b = parent[a], parent[b]

    # Match the original 2x2 block scan order, including the 1000-box cutoff.
    roots = parent[1:]
    first = np.full(len(ids), h * w, dtype=np.int64)
    np.minimum.at(first, roots, (y // 2) * ((w + 1) // 2) + x // 2)
    active = np.flatnonzero(first < h * w)
    order = active[np.argsort(first[active])]
    renumber = np.zeros_like(parent)
    renumber[order] = ids[1 : len(order) + 1]
    labels = renumber[parent]
    k = labels[1:]
    stats = np.zeros((len(order) + 1, 5), np.int32)
    stats[1:, :2] = (w, h)
    np.minimum.at(stats[:, 0], k, x)
    np.minimum.at(stats[:, 1], k, y)
    np.maximum.at(stats[:, 2], k, end)
    np.maximum.at(stats[:, 3], k, y + 1)
    stats[:, 2:4] -= stats[:, :2]
    np.add.at(stats[:, 4], k, end - x)
    return labels[runs], stats
