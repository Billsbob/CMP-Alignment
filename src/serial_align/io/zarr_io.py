import tifffile
import zarr
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def read_tiff(path: Path) -> np.ndarray:
    return tifffile.imread(str(path))

def write_zarr_pyramid(image: np.ndarray, output_path: Path, levels: list[int]):
    root = zarr.open_group(str(output_path), mode='w')
    for level in levels:
        if level == 1:
            data = image
        else:
            data = image[::level, ::level]
        root.create_array(str(level), data=data, chunks=(512, 512), overwrite=True)
        logger.info(f"Created pyramid level {level} at {output_path}")

def load_zarr_level(zarr_path: Path, level: str) -> np.ndarray:
    z = zarr.open_group(str(zarr_path), mode='r')
    return z[level][:]
