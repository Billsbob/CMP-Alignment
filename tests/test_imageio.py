import pytest
import numpy as np
import tifffile
from pathlib import Path
from probe_atlas.imageio import read_image, resample_to_um_per_px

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
    # 32768 -> about 127.5
    assert result[0, 2] == 255.0
    assert np.isclose(result[0, 1], 127.5, atol=0.01)
    assert result[0, 0] == 0.0

def test_read_image_3channel_raises(tmp_path):
    path = tmp_path / "test_3channel.tif"
    data = np.zeros((10, 10, 3), dtype=np.uint8)
    tifffile.imwrite(path, data)
    
    with pytest.raises(ValueError, match="expected 2-D grayscale"):
        read_image(path)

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
