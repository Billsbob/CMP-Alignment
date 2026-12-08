import numpy as np
import cv2
import pytest
from pathlib import Path
from probe_atlas.overlay import save_overlay

def test_save_overlay_rectangle(tmp_path):
    # 1. A 600x400 image with a rectangle mask: 
    # the output file exists, can be read back, and has a pixel of pure red on the outline.
    h, w = 400, 600
    image = np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # Create a rectangle in the mask
    mask[100:300, 100:500] = 255
    
    output_path = tmp_path / "subdir" / "overlay.png"
    save_overlay(image, mask, output_path)
    
    assert output_path.exists()
    
    # Read back
    img_back = cv2.imread(str(output_path))
    assert img_back is not None
    assert img_back.shape == (h, w, 3)
    
    # Check for pure red (0, 0, 255) in BGR
    # The outline should be red. Let's check the pixels on the outline.
    # Thickness is max(2, int(600/400)) = 2.
    # The rectangle was [100:300, 100:500]. Outline should be around those boundaries.
    has_red = np.any(np.all(img_back == [0, 0, 255], axis=-1))
    assert has_red

def test_save_overlay_downscale(tmp_path):
    # 2. A 3000x2000 image: the output's longest side is 1200.
    h, w = 2000, 3000
    image = np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    
    output_path = tmp_path / "large_overlay.png"
    save_overlay(image, mask, output_path, max_side=1200)
    
    img_back = cv2.imread(str(output_path))
    assert max(img_back.shape[:2]) == 1200
    # Check aspect ratio preservation: 3000/2000 = 1.5. 1200 / 1.5 = 800.
    assert img_back.shape[1] == 1200
    assert img_back.shape[0] == 800

def test_save_overlay_no_upscale(tmp_path):
    # 3. A 300x200 image with max_side 1200 is not upscaled (output stays 300 wide).
    h, w = 200, 300
    image = np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    
    output_path = tmp_path / "small_overlay.png"
    save_overlay(image, mask, output_path, max_side=1200)
    
    img_back = cv2.imread(str(output_path))
    assert img_back.shape[1] == 300
    assert img_back.shape[0] == 200

def test_save_overlay_mismatched_shapes(tmp_path):
    # 4. Mismatched shapes raise ValueError.
    image = np.zeros((100, 100), dtype=np.float32)
    mask = np.zeros((100, 101), dtype=np.uint8)
    output_path = tmp_path / "fail.png"
    
    with pytest.raises(ValueError, match="Image and mask must have the same shape"):
        save_overlay(image, mask, output_path)
