import numpy as np
import tifffile
import cv2
from pathlib import Path

def read_image(path: Path) -> np.ndarray:
    img = tifffile.imread(path)
    img = np.squeeze(img)
    
    if img.ndim != 2:
        raise ValueError("expected 2-D grayscale")
    
    dtype = img.dtype
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        img = img.astype(np.float32) * (255.0 / info.max)
    else:
        img = img.astype(np.float32)
        
    return img

def resample_to_um_per_px(img: np.ndarray, src_um: float, dst_um: float) -> np.ndarray:
    if dst_um < src_um:
        raise ValueError("upsampling not allowed")
    
    if dst_um == src_um:
        return img
    
    h, w = img.shape
    new_w = int(round(w * src_um / dst_um))
    new_h = int(round(h * src_um / dst_um))
    
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
