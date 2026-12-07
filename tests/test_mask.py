import numpy as np
import pytest
from src.probe_atlas.mask import create_mask, mask_stats

def test_pale_tissue():
    rng = np.random.default_rng(0)
    image = np.full((512, 512), 240, dtype=np.uint8)
    image[100:401, 100:401] = 232
    noise = rng.integers(0, 6, size=image.shape, dtype=np.uint8) # 0..5 inclusive
    image = image + noise
    
    mask = create_mask(image)
    
    assert mask[250, 250] == 255
    assert mask[20, 20] == 0
    
    rect_pixels = mask[100:401, 100:401]
    fraction_in_mask = (rect_pixels == 255).mean()
    assert fraction_in_mask > 0.85

def test_bright_streak():
    image = np.full((512, 512), 200, dtype=np.uint8)
    image[100:401, 100:401] = 100
    
    # 10-px-wide diagonal line at 255 from (0,0) to (511,511)
    # Using cv2.line for convenience, or manual implementation
    import cv2
    cv2.line(image, (0, 0), (511, 511), 255, thickness=10)
    
    mask = create_mask(image)
    
    # Assert mask covers less than 5% of streak pixels that lie outside the rectangle
    streak_mask = np.zeros_like(image, dtype=np.uint8)
    cv2.line(streak_mask, (0, 0), (511, 511), 255, thickness=10)
    
    outside_rect = np.ones_like(image, dtype=bool)
    outside_rect[100:401, 100:401] = False
    
    streak_outside_pixels = (streak_mask == 255) & outside_rect
    fraction_of_streak_outside_in_mask = (mask[streak_outside_pixels] == 255).mean()
    assert fraction_of_streak_outside_in_mask < 0.05
    
    assert mask[350, 200] == 255 # inside rectangle (row 200, col 350)
    assert mask[200, 350] == 255 # inside rectangle (row 350, col 200)

def test_uint16_agreement():
    rng = np.random.default_rng(0)
    # Test 1 setup
    image8 = np.full((512, 512), 240, dtype=np.uint8)
    image8[100:401, 100:401] = 232
    noise8 = rng.integers(0, 6, size=image8.shape, dtype=np.uint8)
    image8 = image8 + noise8
    mask8 = create_mask(image8)
    
    # uint16 version
    image16 = image8.astype(np.uint16) * 257
    mask16 = create_mask(image16)
    
    agreement = (mask8 == mask16).mean()
    assert agreement > 0.99

def test_mask_stats():
    rng = np.random.default_rng(0)
    image = np.full((512, 512), 240, dtype=np.uint8)
    image[100:401, 100:401] = 232
    noise = rng.integers(0, 6, size=image.shape, dtype=np.uint8)
    image = image + noise
    
    mask = create_mask(image)
    stats = mask_stats(image, mask)
    
    assert 0.30 <= stats["tissue_fraction"] <= 0.40
    assert "bg_level" in stats
    assert "noise" in stats
