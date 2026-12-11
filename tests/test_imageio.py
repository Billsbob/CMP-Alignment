import pytest
import numpy as np
import tifffile
import cv2
from pathlib import Path
from probe_atlas.imageio import read_image, resample_to_um_per_px, read_image_with_info

def test_read_image_uint8(tmp_path):
    path = tmp_path / "test_uint8.tif"
    data = np.array([[0, 127, 255], [0, 127, 255]], dtype=np.uint8)
    tifffile.imwrite(path, data)
    
    result = read_image(path)
    assert result.dtype == np.float32
    assert result.shape == (2, 3)
    assert np.allclose(result[0], [0.0, 127.0, 255.0])

def test_read_image_uint16(tmp_path):
    path = tmp_path / "test_uint16.tif"
    data = np.array([[0, 32768, 65535], [0, 32768, 65535]], dtype=np.uint16)
    tifffile.imwrite(path, data)
    
    result = read_image(path)
    assert result.dtype == np.float32
    assert result.shape == (2, 3)
    # 65535 -> 255.0
    # 32768 -> 128.0 (rounded)
    assert result[0, 2] == 255.0
    assert np.isclose(result[0, 1], 128.0, atol=0.01)
    assert result[0, 0] == 0.0

def test_uint8_gray_ramp(tmp_path):
    # 1. uint8 gray 16x16 ramp (0..255): output equals the input as float32; info bits_per_channel == 8, n_channels == 1.
    arr = np.linspace(0, 255, 256, dtype=np.uint8).reshape(16, 16)
    path = tmp_path / "ramp8.tif"
    tifffile.imwrite(path, arr)
    mono, info = read_image_with_info(path)
    assert np.allclose(mono, arr.astype(np.float32))
    assert info["bits_per_channel"] == 8
    assert info["n_channels"] == 1

def test_uint16_gray_ramp(tmp_path):
    # 2. uint16 version (values * 257): output equals the uint8 ramp; info bits_per_channel == 16.
    arr8 = np.linspace(0, 255, 256, dtype=np.uint8).reshape(16, 16)
    arr16 = arr8.astype(np.uint16) * 257
    path = tmp_path / "ramp16.tif"
    tifffile.imwrite(path, arr16)
    mono, info = read_image_with_info(path)
    assert np.allclose(mono, arr8.astype(np.float32))
    assert info["bits_per_channel"] == 16

def test_rgb_uint8_tiff_red(tmp_path):
    # 3. RGB uint8 TIFF, every pixel (R,G,B) = (255,0,0): output is 76 (within 1); info n_channels == 3.
    arr = np.zeros((10, 10, 3), dtype=np.uint8)
    arr[:, :, 0] = 255
    path = tmp_path / "red8.tif"
    tifffile.imwrite(path, arr)
    mono, info = read_image_with_info(path)
    assert np.all(np.abs(mono - 76) <= 1)
    assert info["n_channels"] == 3

def test_rgb_uint16_tiff_red(tmp_path):
    # 4. The same as 3 with uint16 (*257): output 76 (within 1).
    arr = np.zeros((10, 10, 3), dtype=np.uint16)
    arr[:, :, 0] = 255 * 257
    path = tmp_path / "red16.tif"
    tifffile.imwrite(path, arr)
    mono, info = read_image_with_info(path)
    assert np.all(np.abs(mono - 76) <= 1)

def test_png_cv2_red(tmp_path):
    # 5. PNG written with cv2.imwrite from a BGR array whose pixels are (0,0,255) (red): output 76 (within 1).
    arr = np.zeros((10, 10, 3), dtype=np.uint8)
    arr[:, :, 2] = 255 # BGR -> Red is index 2
    path = tmp_path / "red.png"
    cv2.imwrite(str(path), arr)
    mono, _ = read_image_with_info(path)
    assert np.all(np.abs(mono - 76) <= 1)

def test_bgra_png_red(tmp_path):
    # 6. 4-channel PNG (BGRA, red, alpha 10): output 76 (within 1); info n_channels == 4.
    arr = np.zeros((10, 10, 4), dtype=np.uint8)
    arr[:, :, 2] = 255 # Red
    arr[:, :, 3] = 10  # Alpha
    path = tmp_path / "red_alpha.png"
    cv2.imwrite(str(path), arr)
    mono, info = read_image_with_info(path)
    assert np.all(np.abs(mono - 76) <= 1)
    assert info["n_channels"] == 4

def test_jpeg_gray(tmp_path):
    # 7. JPEG written with cv2.imwrite from a constant gray 100 image: mean of output within 2 of 100.
    arr = np.full((100, 100), 100, dtype=np.uint8)
    path = tmp_path / "gray.jpg"
    cv2.imwrite(str(path), arr)
    mono, _ = read_image_with_info(path)
    assert np.abs(np.mean(mono) - 100) <= 2

def test_tiff_stack_raises(tmp_path):
    # 8. A TIFF of shape (7,20,30) uint8 raises ValueError containing "stack".
    arr = np.zeros((7, 20, 30), dtype=np.uint8)
    path = tmp_path / "stack.tif"
    tifffile.imwrite(path, arr)
    with pytest.raises(ValueError, match="stack"):
        read_image(path)

def test_unsupported_format_raises(tmp_path):
    # 9. A file named x.psd raises ValueError containing "unsupported".
    path = tmp_path / "x.psd"
    path.write_bytes(b"fake psd")
    with pytest.raises(ValueError, match="unsupported"):
        read_image(path)

def test_unicode_path(tmp_path):
    # 10. A file inside a folder named "é ü" reads correctly.
    d = tmp_path / "é ü"
    d.mkdir()
    path = d / "test.png"
    arr = np.full((10, 10), 128, dtype=np.uint8)
    # Using cv2.imencode + path.write_bytes to avoid cv2.imwrite unicode issue on Windows
    success, encoded_img = cv2.imencode(".png", arr)
    assert success
    path.write_bytes(encoded_img.tobytes())
    mono, _ = read_image_with_info(path)
    assert np.allclose(mono, 128.0)

def test_resample_to_um_per_px_success():
    img = np.zeros((100, 200), dtype=np.float32)
    # resample 200x100 from 0.25 to 0.5 gives 100x50
    result = resample_to_um_per_px(img, 0.25, 0.5)
    assert result.shape == (50, 100)

def test_resample_upsampling_raises():
    img = np.zeros((10, 10), dtype=np.float32)
    with pytest.raises(ValueError, match="upsampling not allowed"):
        resample_to_um_per_px(img, 0.5, 0.25)

def test_resample_equal_sizes_return_same():
    img = np.random.rand(10, 10).astype(np.float32)
    result = resample_to_um_per_px(img, 0.5, 0.5)
    assert result is img


def test_palette_tiff(tmp_path):
    idx = np.arange(256, dtype=np.uint8).reshape(16, 16)
    path = tmp_path / "palette.tif"

    # a. Gray ramp palette
    cmap = np.tile((np.arange(256) * 257).astype(np.uint16), (3, 1))
    tifffile.imwrite(path, idx, photometric="palette", colormap=cmap)
    mono, info = read_image_with_info(path)
    assert np.allclose(mono, idx.astype(np.float32))
    assert info["indexed"] is True
    assert info["n_channels"] == 1

    # b. Reversed gray ramp
    tifffile.imwrite(path, idx, photometric="palette", colormap=cmap[:, ::-1].copy())
    mono = read_image(path)
    assert np.allclose(mono, 255.0 - idx.astype(np.float32))

    # c. Gray ramp with last entry modified
    cmap3 = cmap.copy()
    cmap3[:, 255] = 254 * 257
    tifffile.imwrite(path, idx, photometric="palette", colormap=cmap3)
    mono = read_image(path)
    assert mono.max() == 254
    assert np.allclose(mono.flatten()[:255], idx.flatten()[:255].astype(np.float32))

    # d. Colour palette
    cmap_color = np.zeros((3, 256), dtype=np.uint16)
    cmap_color[0, 0] = 65535  # red
    cmap_color[2, 1] = 65535  # blue
    tifffile.imwrite(path, idx, photometric="palette", colormap=cmap_color)
    mono, info = read_image_with_info(path)
    # 0.299 * 255 + 0.587 * 0 + 0.114 * 0 = 76.245 -> 76
    # 0.299 * 0 + 0.587 * 0 + 0.114 * 255 = 29.07 -> 29
    assert mono[0, 0] == 76
    assert mono[0, 1] == 29
    assert info["n_channels"] == 3

    # e. Plain uint8 TIFF
    path_plain = tmp_path / "plain.tif"
    tifffile.imwrite(path_plain, idx)
    mono = read_image(path_plain)
    assert np.allclose(mono, idx.astype(np.float32))
