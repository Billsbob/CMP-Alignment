import numpy as np
import pytest
from src.probe_atlas.features_overview import overview_features, FEATURE_NAMES

def test_overview_features():
    rng = np.random.default_rng(0)
    image = np.full((512, 512), 240, dtype=np.float32)
    # rectangle (100,100)-(300,300) set to 80
    # Note: typically (y1,x1)-(y2,x2) or (x1,y1)-(x2,y2). 
    # Usually inclusive-exclusive. 100:300 is 200 pixels.
    image[100:300, 100:300] = 80
    
    # add integer noise 0..3 to every pixel
    noise = rng.integers(0, 4, size=image.shape)
    image += noise.astype(np.float32)
    
    # mask = the rectangle, 255
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[100:300, 100:300] = 255
    
    um_per_px = 10.0
    
    # Run features
    feats = overview_features(image, mask, um_per_px)
    
    # 1. returned keys == FEATURE_NAMES and all values finite.
    assert list(feats.keys()) == FEATURE_NAMES
    for k, v in feats.items():
        assert np.isfinite(v), f"Value for {k} is not finite: {v}"
        assert isinstance(v, float)
    
    # 2. tissue_fraction is within 0.01 of the rectangle area / image area
    expected_fraction = (200 * 200) / (512 * 512)
    assert pytest.approx(feats["tissue_fraction"], abs=0.01) == expected_fraction
    
    # 3. od_p50 > 0.3 and bg_level is within 3 of 241.5.
    assert feats["od_p50"] > 0.3
    assert pytest.approx(feats["bg_level"], abs=3.0) == 241.5
    
    # 4. A mask with two separate rectangles gives n_pieces == 2; the single rectangle gives 1.
    assert feats["n_pieces"] == 1.0
    
    mask2 = np.zeros((512, 512), dtype=np.uint8)
    mask2[100:150, 100:150] = 255
    mask2[250:300, 250:300] = 255
    feats2 = overview_features(image, mask2, um_per_px)
    assert feats2["n_pieces"] == 2.0
    
    # 5. Doubling um_per_px multiplies tissue_area_mm2 by 4 (within 1e-6 relative).
    feats_double = overview_features(image, mask, um_per_px * 2)
    assert pytest.approx(feats_double["tissue_area_mm2"], rel=1e-6) == feats["tissue_area_mm2"] * 4
    
    # 6. Empty mask raises ValueError; mismatched shapes raise ValueError.
    with pytest.raises(ValueError, match="empty mask"):
        overview_features(image, np.zeros_like(mask), um_per_px)
        
    with pytest.raises(ValueError):
        overview_features(image, mask[:100, :100], um_per_px)

def test_largest_piece_fraction():
    # Additional check for largest_piece_fraction
    image = np.full((512, 512), 240, dtype=np.float32)
    mask = np.zeros((512, 512), dtype=np.uint8)
    # Two pieces: 100x100 and 50x50
    mask[100:200, 100:200] = 255 # 10000 pixels
    mask[300:350, 300:350] = 255 # 2500 pixels
    # total pixels = 12500
    # largest fraction = 10000 / 12500 = 0.8
    
    feats = overview_features(image, mask, 1.0)
    assert pytest.approx(feats["largest_piece_fraction"]) == 0.8
    assert feats["n_pieces"] == 2.0
