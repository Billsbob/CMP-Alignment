import pytest
from pathlib import Path
import numpy as np
import zarr
import cv2
from serial_align.io.metadata import parse_filename
from serial_align.preprocess.masking import create_mask
from serial_align.config import DatasetConfig
from pathlib import Path

def test_parse_filename():
    meta = parse_filename("5738_24_EAK_20x_03_E.tif")
    assert meta["series"] == "5738"
    assert meta["slide"] == 24
    assert meta["objective"] == "20x"
    assert meta["well"] == 3
    assert meta["probe"] == "E"

def test_create_mask():
    # Create a 100x100 dummy image with a dark square
    img = np.ones((100, 100), dtype=np.uint8) * 255
    img[25:75, 25:75] = 0
    config = DatasetConfig(
        raw_data_dir=Path("."),
        processed_data_dir=Path("."),
        metadata_path=Path("."),
        target_pixel_size_um=0.1
    )
    mask = create_mask(img, config)
    assert mask.shape == (100, 100)
    assert mask[50, 50] == 255
    assert mask[0, 0] == 0
