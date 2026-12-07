import pytest
import pandas as pd
from pathlib import Path
from probe_atlas.manifest import load_manifest, find_missing_files

@pytest.fixture
def valid_df_dict():
    return {
        "image_id": ["img1", "img2"],
        "file": ["file1.tif", "file2.tif"],
        "species": ["human", "mouse"],
        "condition": ["ctrl", "test"],
        "tissue": ["brain", "liver"],
        "probe": ["p1", "p2"],
        "um_per_px": [0.5, 1.0],
        "source_type": ["raw16", "fiji8"],
        "batch": ["b1", "b2"]
    }

def create_csv(tmp_path, data_dict):
    csv_path = tmp_path / "manifest.csv"
    pd.DataFrame(data_dict).to_csv(csv_path, index=False)
    return csv_path

def test_load_manifest_passing(tmp_path, valid_df_dict):
    csv_path = create_csv(tmp_path, valid_df_dict)
    df = load_manifest(csv_path)
    assert len(df) == 2
    assert df["image_id"].iloc[0] == "img1"

def test_load_manifest_missing_column(tmp_path, valid_df_dict):
    del valid_df_dict["batch"]
    csv_path = create_csv(tmp_path, valid_df_dict)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_manifest(csv_path)

def test_load_manifest_empty_value(tmp_path, valid_df_dict):
    valid_df_dict["species"][0] = ""
    csv_path = create_csv(tmp_path, valid_df_dict)
    with pytest.raises(ValueError, match="Empty values found in required column: species"):
        load_manifest(csv_path)

def test_load_manifest_duplicate_image_id(tmp_path, valid_df_dict):
    valid_df_dict["image_id"] = ["img1", "img1"]
    csv_path = create_csv(tmp_path, valid_df_dict)
    with pytest.raises(ValueError, match="Duplicate image_id found"):
        load_manifest(csv_path)

def test_load_manifest_invalid_um_per_px_not_number(tmp_path, valid_df_dict):
    valid_df_dict["um_per_px"] = ["not_a_number", 1.0]
    csv_path = create_csv(tmp_path, valid_df_dict)
    with pytest.raises(ValueError, match="um_per_px must be a number"):
        load_manifest(csv_path)

def test_load_manifest_invalid_um_per_px_negative(tmp_path, valid_df_dict):
    valid_df_dict["um_per_px"] = [-0.1, 1.0]
    csv_path = create_csv(tmp_path, valid_df_dict)
    with pytest.raises(ValueError, match="um_per_px must be > 0"):
        load_manifest(csv_path)

def test_load_manifest_invalid_source_type(tmp_path, valid_df_dict):
    valid_df_dict["source_type"] = ["invalid", "raw16"]
    csv_path = create_csv(tmp_path, valid_df_dict)
    with pytest.raises(ValueError, match="Invalid source_type values"):
        load_manifest(csv_path)

def test_find_missing_files(tmp_path, valid_df_dict):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "file1.tif").touch()
    # file2.tif is missing
    
    df = pd.DataFrame(valid_df_dict)
    missing = find_missing_files(df, data_dir)
    assert missing == ["file2.tif"]

def test_load_manifest_strips_whitespace(tmp_path, valid_df_dict):
    valid_df_dict["species"] = [" human ", "mouse"]
    csv_path = create_csv(tmp_path, valid_df_dict)
    df = load_manifest(csv_path)
    assert df["species"].iloc[0] == "human"
