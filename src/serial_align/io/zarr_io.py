import tifffile
import zarr
import numpy as np
import cv2
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def read_tiff(path: Path) -> np.ndarray:
    return tifffile.imread(str(path))

def write_zarr_pyramid(image: np.ndarray, output_path: Path, levels: list[int], source_dtype: str):
    root = zarr.open_group(str(output_path), mode='w')
    root.attrs["source_dtype"] = str(source_dtype)
    
    for level in levels:
        if level == 1:
            data = image
        else:
            # Block-mean pyramid using cv2.boxFilter
            # boxFilter is equivalent to local mean if normalized=True
            # We want to downsample by 'level', so we can use cv2.resize with INTER_AREA
            # INTER_AREA is recommended for shrinking as it's equivalent to block-mean
            h, w = image.shape[:2]
            data = cv2.resize(image, (w // level, h // level), interpolation=cv2.INTER_AREA)
        
        root.create_array(str(level), data=data, chunks=(512, 512), overwrite=True)
        logger.info(f"Created pyramid level {level} at {output_path}")

def load_zarr_level(zarr_path: Path, level: str) -> np.ndarray:
    z = zarr.open_group(str(zarr_path), mode='r')
    return z[level][:]
