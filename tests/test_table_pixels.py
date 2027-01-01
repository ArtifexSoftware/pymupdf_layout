import numpy as np

from pymupdf.layout import table_util
from pymupdf.layout._table_pixels import resize_area, resize_linear


def test_table_grayscale_rounds_like_the_022_model():
    # Include dark green, which would truncate to zero with layout grayscale.
    bgr = np.array([[[0, 0, 255], [0, 1, 0], [255, 0, 0], [0, 255, 0],
                     [17, 98, 24], [255, 255, 255]]], dtype=np.uint8)
    tf = table_util.make_resize_pad(6, 1, 6, 1)
    canvas = table_util.render_crop_canvas(bgr, (0, 0, 6, 1), tf)
    np.testing.assert_array_equal(canvas, [[76, 1, 29, 150, 67, 255]])


def test_table_area_resize():
    crop = np.array([[0, 7, 13, 31, 97], [255, 201, 99, 77, 56],
                     [72, 35, 14, 193, 200]], dtype=np.uint8)
    np.testing.assert_array_equal(resize_area(crop, (3, 2)), [[80, 49, 69], [116, 74, 153]])
    # Exact 2x2 decimation rounds half up.
    np.testing.assert_array_equal(resize_area(np.array([[0, 0], [0, 2]], np.uint8), (1, 1)), [[1]])


def test_table_linear_resize_handles_gray_and_bgr():
    gray = np.array([[10, 43], [24, 255]], dtype=np.uint8)
    expected = np.array([[10, 18, 35, 43], [17, 50, 116, 149],
                         [24, 82, 197, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(resize_linear(gray, (4, 3)), expected)
    bgr = np.dstack([gray, gray[:, ::-1], gray])
    np.testing.assert_array_equal(resize_linear(bgr, (4, 3)), np.dstack([expected, expected[:, ::-1], expected]))


def test_narrow_table_keeps_one_pixel():
    gray = np.full((1024, 2), 37, dtype=np.uint8)
    tf = table_util.make_resize_pad(2, 1024, 150, 150)
    canvas = table_util.render_crop_canvas(gray, (0, 0, 2, 1024), tf)
    assert tf["new_w"] == 1
    np.testing.assert_array_equal(canvas[:, tf["pad_x"]], np.full(150, 37, dtype=np.uint8))
