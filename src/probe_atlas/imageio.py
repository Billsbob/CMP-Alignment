import numpy as np
import tifffile
import cv2
from pathlib import Path

def _load_raw(path: Path):
    """Return (array, channel_order). channel_order is "rgb" for tifffile, "bgr" for cv2."""
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        return np.squeeze(tifffile.imread(path)), "rgb"
    if ext in (".png", ".jpg", ".jpeg", ".bmp"):
        data = np.fromfile(str(path), dtype=np.uint8)
        arr = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError(f"could not decode {path.name}")
        return arr, "bgr"
    raise ValueError(f"unsupported format '{ext}'; export to TIFF or PNG")


def read_image_with_info(path: Path):
    """Return (mono, info). mono: 2-D float32 of whole numbers 0-255 (as an 8-bit mono image would be).
    info: original_dtype, bits_per_channel, n_channels, height, width."""
    path = Path(path)
    arr, order = _load_raw(path)
    if arr.ndim == 3:
        if arr.shape[2] in (3, 4):
            pass
        elif arr.shape[0] in (3, 4) and arr.shape[2] > 4:
            arr = np.moveaxis(arr, 0, -1)
        else:
            raise ValueError(f"unexpected shape {arr.shape}: stack or unsupported layout; export a single plane")
    elif arr.ndim != 2:
        raise ValueError(f"unexpected shape {arr.shape}")
    n_channels = 1 if arr.ndim == 2 else arr.shape[2]
    info = {"original_dtype": str(arr.dtype), "bits_per_channel": int(arr.dtype.itemsize * 8),
            "n_channels": int(n_channels), "height": int(arr.shape[0]), "width": int(arr.shape[1])}
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) * (255.0 / np.iinfo(arr.dtype).max)
    else:
        arr = arr.astype(np.float32)
        if arr.max() <= 1.0:
            arr = arr * 255.0
    if arr.ndim == 3:
        arr = np.ascontiguousarray(arr[:, :, :3])
        code = cv2.COLOR_RGB2GRAY if order == "rgb" else cv2.COLOR_BGR2GRAY
        arr = cv2.cvtColor(arr, code)
    mono = np.clip(np.rint(arr), 0, 255).astype(np.float32)
    return mono, info


def read_image(path: Path) -> np.ndarray:
    return read_image_with_info(path)[0]

def resample_to_um_per_px(img: np.ndarray, src_um: float, dst_um: float) -> np.ndarray:
    if dst_um < src_um:
        raise ValueError("upsampling not allowed")
    
    if dst_um == src_um:
        return img
    
    h, w = img.shape
    new_w = int(round(w * src_um / dst_um))
    new_h = int(round(h * src_um / dst_um))
    
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
