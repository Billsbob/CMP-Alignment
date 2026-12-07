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
    del valid_df_dict["species"]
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
    with pytest.raises(ValueError, match=r"Duplicate image_id found: \['img1'\]"):
        load_manifest(csv_path)

def test_load_manifest_duplicate_stem(tmp_path):
    data = {
        "file": ["a.tif", "a.tiff"],
        "species": ["human", "mouse"],
        "tissue": ["brain", "liver"],
        "probe": ["p1", "p2"],
        "um_per_px": [0.5, 1.0]
    }
    csv_path = create_csv(tmp_path, data)
    with pytest.raises(ValueError, match=r"Duplicate image_id found: \['a'\]"):
        load_manifest(csv_path)

def test_load_manifest_invalid_um_per_px_not_number(tmp_path, valid_df_dict):
    valid_df_dict["um_per_px"] = ["not_a_number", "1.0"]
    csv_path = create_csv(tmp_path, valid_df_dict)
    with pytest.raises(ValueError, match="um_per_px must be a number, got: not_a_number"):
        load_manifest(csv_path)

def test_load_manifest_invalid_um_per_px_negative(tmp_path, valid_df_dict):
    valid_df_dict["um_per_px"] = [-0.1, 1.0]
    csv_path = create_csv(tmp_path, valid_df_dict)
    with pytest.raises(ValueError, match="um_per_px must be > 0"):
        load_manifest(csv_path)


def test_load_manifest_only_required_columns(tmp_path):
    required_data = {
        "file": ["file1.tif"],
        "species": ["human"],
        "tissue": ["brain"],
        "probe": ["p1"],
        "um_per_px": [0.5]
    }
    csv_path = create_csv(tmp_path, required_data)
    df = load_manifest(csv_path)
    assert df["image_id"].iloc[0] == "file1"
    assert df["condition"].iloc[0] == "unknown"
    assert df["source_type"].iloc[0] == "unknown"
    assert df["batch"].iloc[0] == "unknown"
    assert df["notes"].iloc[0] == ""

def test_load_manifest_explicit_image_id(tmp_path):
    data = {
        "image_id": [" explicit "],
        "file": ["file1.tif"],
        "species": ["human"],
        "tissue": ["brain"],
        "probe": ["p1"],
        "um_per_px": [0.5]
    }
    csv_path = create_csv(tmp_path, data)
    df = load_manifest(csv_path)
    assert df["image_id"].iloc[0] == "explicit"

def test_load_manifest_empty_optional_cells(tmp_path, valid_df_dict):
    valid_df_dict["source_type"][0] = ""
    valid_df_dict["condition"][1] = ""
    csv_path = create_csv(tmp_path, valid_df_dict)
    df = load_manifest(csv_path)
    assert df["source_type"].iloc[0] == "unknown"
    assert df["condition"].iloc[1] == "unknown"

def test_load_manifest_numeric_and_date_strings(tmp_path):
    data = {
        "file": ["f1.tif", "f2.tif", "f3.tif"],
        "species": ["human", "human", "human"],
        "tissue": ["brain", "brain", "brain"],
        "probe": ["p1", "p1", "p1"],
        "um_per_px": ["1.0", "1.0", "1.0"],
        "condition": ["1", "2", "3"],
        "batch": ["11/1/2026", "11/1/2026", ""]
    }
    csv_path = create_csv(tmp_path, data)
    df = load_manifest(csv_path)
    assert list(df["condition"]) == ["1", "2", "3"]
    assert list(df["batch"]) == ["11/1/2026", "11/1/2026", "unknown"]

def test_load_manifest_utf8_bom(tmp_path):
    csv_content = "\ufefffile,species,tissue,probe,um_per_px\nf1.tif,h,t,p,1.0\n"
    csv_path = tmp_path / "bom.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(csv_content)
    df = load_manifest(csv_path)
    assert df.columns[0] == "file"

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
