import cv2
import numpy as np


def _to_float_255(image: np.ndarray) -> np.ndarray:
    """Common 0-255 float scale for any integer bit depth (8/16-bit); floats assumed 0-255."""
    if np.issubdtype(image.dtype, np.integer):
        return image.astype(np.float32) * (255.0 / np.iinfo(image.dtype).max)
    return image.astype(np.float32)


def _valid_mask(img: np.ndarray, nodata_value) -> np.ndarray:
    """True where pixels carry data. With nodata_value (e.g. 255 for the empty canvas of a photomerge),
    pixels at or above that value, plus a 4-pixel margin around them, are excluded."""
    if nodata_value is None:
        return np.ones(img.shape, dtype=bool)
    nd = (img >= float(nodata_value) - 0.5).astype(np.uint8)
    return cv2.dilate(nd, np.ones((9, 9), np.uint8)) == 0


def estimate_background(smooth: np.ndarray, valid: np.ndarray | None = None) -> tuple[float, float]:
    """Return (background_level, noise_sigma) for a bright-background brightfield image.

    Background = the BRIGHTEST well-populated histogram peak among valid pixels (tissue is always darker
    than glass). Noise sigma is measured one-sided, on valid pixels at or above the background level.
    """
    vals = smooth.ravel() if valid is None else smooth[valid]
    hist, edges = np.histogram(vals, bins=256, range=(0.0, 255.0))
    centers = 0.5 * (edges[:-1] + edges[1:])
    populated = np.flatnonzero(hist >= 0.25 * hist.max())
    peak = populated.max()
    lo, hi = max(peak - 3, 0), min(peak + 4, 256)
    bg = float(np.average(centers[lo:hi], weights=hist[lo:hi] + 1e-9))
    upper = vals[(vals >= bg) & (vals < bg + 25.0)]
    sigma = 1.4826 * float(np.median(upper - bg)) if upper.size else 1.0
    return bg, max(sigma, 1e-3)


def create_mask(image: np.ndarray, morphology_kernel_size: int = 7, sigma: float = 2.0, k_sigma: float = 6.0,
                min_offset: float = 3.0, texture_ksize: int = 7, texture_thresh: float = 3.0,
                min_area_frac: float = 5e-4, nodata_value: float | None = None) -> np.ndarray:
    """Tissue mask (uint8, 0/255) for dark/pale tissue on a bright background.

    Two cues, OR-ed: darkness (below background by max(k_sigma*noise, min_offset)) and texture.
    Anything brighter than the background is never tissue. Accepts 8- or 16-bit input.
    nodata_value: gray level (0-255 scale) of empty canvas to ignore, e.g. 255 for Photoshop photomerges.
    """
    img = _to_float_255(image)
    smooth = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    valid = _valid_mask(img, nodata_value)

    bg, noise = estimate_background(smooth, valid)
    offset = max(k_sigma * noise, min_offset)
    dark = (smooth < (bg - offset)) & valid

    k = (texture_ksize, texture_ksize)
    mean = cv2.blur(smooth, k)
    std = np.sqrt(np.maximum(cv2.blur(smooth * smooth, k) - mean * mean, 0.0))
    ref = std[valid & (smooth >= bg - noise)]
    bg_std = float(np.median(ref)) if ref.size else 0.0
    textured = (std > bg_std + texture_thresh) & (smooth <= bg) & valid

    mask = (dark | textured).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morphology_kernel_size, morphology_kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(50, int(min_area_frac * mask.size))
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    mask = (keep[labels].astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)
    return mask


def mask_stats(image: np.ndarray, mask: np.ndarray, nodata_value: float | None = None) -> dict:
    img = _to_float_255(image)
    smooth = cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)
    bg, noise = estimate_background(smooth, _valid_mask(img, nodata_value))
    return {"bg_level": float(bg), "noise": float(noise), "tissue_fraction": float((mask > 0).mean())}
