import numpy as np
import tifffile
import cv2
from pathlib import Path

def _read_palette_tiff(path: Path):
    """If the TIFF is an indexed-colour (palette) image, return (mono, info), otherwise None.

    Each palette entry is converted to luminance (0.299 R + 0.587 G + 0.114 B) on a 0-255 scale, then
    the image indices are looked up in that table. A gray ramp therefore comes out as its gray values,
    and a coloured palette is handled like an RGB image.
    """
    with tifffile.TiffFile(path) as t:
        page = t.pages[0]
        if int(page.photometric) != 3 or page.colormap is None:      # 3 = PALETTE in the TIFF spec
            return None
        idx = np.squeeze(page.asarray())
        cmap = np.asarray(page.colormap, dtype=np.float64)          # shape (3, 2**bits), values 0..65535
    if idx.ndim != 2:
        raise ValueError(f"unexpected palette image shape {idx.shape}")
    lut = ((0.299 * cmap[0] + 0.587 * cmap[1] + 0.114 * cmap[2]) * (255.0 / 65535.0)).astype(np.float32)
    if int(idx.max()) >= len(lut):
        raise ValueError("palette index outside the colormap")
    mono = np.clip(np.rint(lut[idx]), 0, 255).astype(np.float32)
    is_gray = bool(np.allclose(cmap[0], cmap[1], atol=257) and np.allclose(cmap[1], cmap[2], atol=257))
    info = {"original_dtype": str(idx.dtype), "bits_per_channel": int(idx.dtype.itemsize * 8),
            "n_channels": 1 if is_gray else 3, "height": int(idx.shape[0]), "width": int(idx.shape[1]),
            "indexed": True}
    return mono, info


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
    if path.suffix.lower() in (".tif", ".tiff"):
        palette = _read_palette_tiff(path)
        if palette is not None:
            return palette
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
