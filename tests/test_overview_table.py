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
    assert "image_id" in features_df.columns
    for col in ["tissue_fraction", "bg_level"]:
        assert col in features_df.columns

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
