import pytest
from pathlib import Path
from serial_align.io.metadata import parse_filename, get_um_per_px

def test_parse_filename():
    # Standard name
    parsed = parse_filename("5738_24_20x_03_E.tif")
    assert parsed["series"] == "5738"
    assert parsed["slide"] == 24
    assert parsed["objective"] == "20x"
    assert parsed["well"] == 3
    assert parsed["probe"] == "E"
    assert parsed["initials"] is None

    # Name with initials
    parsed = parse_filename("5738_24_AB_20x_03_E.tif")
    assert parsed["series"] == "5738"
    assert parsed["slide"] == 24
    assert parsed["initials"] == "AB"
    assert parsed["objective"] == "20x"
    assert parsed["well"] == 3
    assert parsed["probe"] == "E"

    # Alphanumeric probe
    parsed = parse_filename("5738_24_20x_03_Probe1.tif")
    assert parsed["probe"] == "Probe1"

    # .tiff extension
    parsed = parse_filename("5738_24_20x_03_E.tiff")
    assert parsed["probe"] == "E"

def test_parse_bad_filename():
    with pytest.raises(ValueError):
        parse_filename("bad_name.tif")
    
    with pytest.raises(ValueError):
        parse_filename("5738_24_20x_E.tif") # missing well

def test_get_um_per_px(tmp_path):
    config_file = tmp_path / "test_scales.toml"
    config_file.write_text('[scales]\n"20x" = 0.5\n"10x" = 1.0\n')
    
    assert get_um_per_px("20x", config_file) == 0.5
    assert get_um_per_px("10x", config_file) == 1.0
    
    with pytest.raises(ValueError, match="Objective '40x' not found"):
        get_um_per_px("40x", config_file)

def test_get_um_per_px_missing_file():
    with pytest.raises(FileNotFoundError):
        get_um_per_px("20x", Path("non_existent.toml"))
