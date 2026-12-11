import pytest
import pandas as pd
import numpy as np
import tifffile
from pathlib import Path
from probe_atlas.overview_table import build_overview_table, save_table

def create_test_image(path: Path, shape=(300, 400), background=240, rect_value=80, dtype=np.uint8):
    img = np.full(shape, background, dtype=dtype)
    if rect_value is not None:
        # add a dark rectangle in the middle
        img[100:200, 150:250] = rect_value
    tifffile.imwrite(path, img)

@pytest.fixture
def test_data(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    
    # 1. uint8 valid
    create_test_image(data_dir / "img1.tif", background=240, rect_value=80, dtype=np.uint8)
    # 2. uint8 valid
    create_test_image(data_dir / "img2.tif", background=240, rect_value=80, dtype=np.uint8)
    # 3. uint16 valid (values multiplied by 257)
    create_test_image(data_dir / "img3.tif", background=240*257, rect_value=80*257, dtype=np.uint16)
    
    manifest = pd.DataFrame([
        {"image_id": "id1", "file": "img1.tif", "um_per_px": 0.5},
        {"image_id": "id2", "file": "img2.tif", "um_per_px": 0.5},
        {"image_id": "id3", "file": "img3.tif", "um_per_px": 0.5},
    ])
    
    return manifest, data_dir

def test_valid_images(test_data):
    manifest, data_dir = test_data
    features_df, failures_df = build_overview_table(manifest, data_dir, 1.0)
    
    assert len(features_df) == 3
    assert len(failures_df) == 0
    
    # Check column order
    from probe_atlas.features_overview import FEATURE_NAMES
    expected_cols = ["image_id", "original_dtype", "bits_per_channel", "n_channels", "wall_fraction"] + FEATURE_NAMES
    assert list(features_df.columns) == expected_cols
    
    # Check uint16 test image (id3)
    id3_row = features_df[features_df.image_id == "id3"].iloc[0]
    assert id3_row.bits_per_channel == 16
    assert id3_row.n_channels == 1
    assert id3_row.original_dtype == "uint16"

def test_missing_file(test_data):
    manifest, data_dir = test_data
    manifest.loc[len(manifest)] = ["id4", "missing.tif", 0.5]
    
    features_df, failures_df = build_overview_table(manifest, data_dir, 1.0)
    
    assert len(features_df) == 3
    assert len(failures_df) == 1
    assert failures_df.iloc[0].image_id == "id4"
    assert failures_df.iloc[0].stage == "read"

def test_upsampling_fail(test_data):
    manifest, data_dir = test_data
    # target 1.0, row um_per_px 2.0 -> upsampling (fail)
    manifest.loc[len(manifest)] = ["id_fail", "img1.tif", 2.0]
    
    features_df, failures_df = build_overview_table(manifest, data_dir, 1.0)
    
    # img1.tif was already in first 3 rows, so we should have 4 success rows and 1 failure
    assert len(features_df) == 3
    assert len(failures_df) == 1
    assert failures_df.iloc[0].image_id == "id_fail"
    assert failures_df.iloc[0].stage == "resample"

def test_constant_image_fail(test_data):
    manifest, data_dir = test_data
    create_test_image(data_dir / "constant.tif", background=240, rect_value=None)
    manifest.loc[len(manifest)] = ["id_const", "constant.tif", 0.5]
    
    features_df, failures_df = build_overview_table(manifest, data_dir, 1.0)
    
    assert len(features_df) == 3
    assert len(failures_df) == 1
    assert failures_df.iloc[0].image_id == "id_const"
    assert failures_df.iloc[0].stage in ["mask", "features"]

def test_save_table(test_data, tmp_path):
    manifest, data_dir = test_data
    features_df, _ = build_overview_table(manifest, data_dir, 1.0)
    
    save_path = tmp_path / "subdir" / "table.csv"
    save_table(features_df, save_path)
    
    assert save_path.exists()
    df_read = pd.read_csv(save_path)
    assert df_read.shape == features_df.shape
    assert list(df_read.columns) == list(features_df.columns)

def create_scene_tiff(path: Path, with_wall: bool):
    import cv2
    rng = np.random.default_rng(0)
    img = 240.0 + rng.normal(0, 1.0, (600, 800))
    img[200:400, 250:600] = 150 + rng.normal(0, 12, (200, 350))
    if with_wall:
        w = np.zeros((600, 800), dtype=np.float32)
        cv2.circle(w, (0, 0), 160, 1.0, -1)
        w = cv2.GaussianBlur(w, (0, 0), 13)
        img = img * (1 - w) + 60 * w + rng.normal(0, 1.5, (600, 800)) * w
    img = np.clip(img, 0, 255).astype(np.uint8)
    tifffile.imwrite(path, img)

def test_walls_stage_A(tmp_path):
    # Test A (with_wall=True; manifest um_per_px 0.5, target 0.5): wall_fraction is between 0.15 and 0.30,
    # and tissue_fraction is below 0.19.
    data_dir = tmp_path / "data_a"
    data_dir.mkdir()
    path = data_dir / "scene_a.tif"
    create_scene_tiff(path, with_wall=True)
    
    manifest = pd.DataFrame([
        {"image_id": "id_a", "file": "scene_a.tif", "um_per_px": 0.5}
    ])
    
    features_df, failures_df = build_overview_table(manifest, data_dir, 0.5)
    assert len(failures_df) == 0
    row = features_df.iloc[0]
    assert 0.15 <= row.wall_fraction <= 0.30
    assert row.tissue_fraction < 0.19

def test_walls_stage_B(tmp_path):
    # Test B (with_wall=False): wall_fraction == 0.0 and tissue_fraction is between 0.13 and 0.19.
    data_dir = tmp_path / "data_b"
    data_dir.mkdir()
    path = data_dir / "scene_b.tif"
    create_scene_tiff(path, with_wall=False)
    
    manifest = pd.DataFrame([
        {"image_id": "id_b", "file": "scene_b.tif", "um_per_px": 0.5}
    ])
    
    features_df, failures_df = build_overview_table(manifest, data_dir, 0.5)
    assert len(failures_df) == 0
    row = features_df.iloc[0]
    assert row.wall_fraction == 0.0
    assert 0.13 <= row.tissue_fraction <= 0.19

def test_walls_stage_C(tmp_path):
    # Test C: a manifest without a source_type column still works.
    data_dir = tmp_path / "data_c"
    data_dir.mkdir()
    path = data_dir / "scene_c.tif"
    create_scene_tiff(path, with_wall=False)
    
    # Manifest WITHOUT source_type
    manifest = pd.DataFrame([
        {"image_id": "id_c", "file": "scene_c.tif", "um_per_px": 0.5}
    ])
    
    features_df, failures_df = build_overview_table(manifest, data_dir, 0.5)
    assert len(failures_df) == 0
    assert len(features_df) == 1

def test_rgb_image(tmp_path):
    data_dir = tmp_path / "data_rgb"
    data_dir.mkdir()
    path = data_dir / "rgb.tif"
    
    # Add a test with an RGB uint8 TIFF (400x300x3, background (240,240,240), dark rectangle (80,80,80))
    # Note: shape in create_test_image is (h, w), but description says 400x300x3 which usually means WxHxC.
    # tifffile/numpy expects (H, W, C).
    img = np.full((300, 400, 3), 240, dtype=np.uint8)
    img[80:180, 80:180] = 80 # Just some rectangle
    tifffile.imwrite(path, img)
    
    manifest = pd.DataFrame([
        {"image_id": "rgb_id", "file": "rgb.tif", "um_per_px": 1.0},
    ])
    
    features_df, failures_df = build_overview_table(manifest, data_dir, 1.0)
    
    assert len(failures_df) == 0
    assert len(features_df) == 1
    row = features_df.iloc[0]
    assert row.image_id == "rgb_id"
    assert row.n_channels == 3
    assert row.original_dtype == "uint8"
    assert row.bits_per_channel == 8
