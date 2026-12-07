import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)


def _to_float_255(image: np.ndarray) -> np.ndarray:
    """Common 0-255 float scale for any integer bit depth (8/16-bit); floats assumed 0-255."""
    if np.issubdtype(image.dtype, np.integer):
        return image.astype(np.float32) * (255.0 / np.iinfo(image.dtype).max)
    return image.astype(np.float32)


def estimate_background(smooth: np.ndarray) -> tuple[float, float]:
    """Return (background_level, noise_sigma) for a bright-background brightfield image.

    Background = the BRIGHTEST well-populated histogram peak (tissue is always darker than glass,
    so this still works when tissue fills most of the field). Noise sigma is measured one-sided,
    on pixels at or above the background level, so tissue pixels cannot inflate it.
    """
    hist, edges = np.histogram(smooth, bins=256, range=(0.0, 255.0))
    centers = 0.5 * (edges[:-1] + edges[1:])
    populated = np.flatnonzero(hist >= 0.25 * hist.max())
    peak = populated.max()                                   # brightest populated bin
    lo, hi = max(peak - 3, 0), min(peak + 4, 256)
    bg = float(np.average(centers[lo:hi], weights=hist[lo:hi] + 1e-9))
    upper = smooth[(smooth >= bg) & (smooth < bg + 25.0)]    # exclude bright streaks/debris
    sigma = 1.4826 * float(np.median(upper - bg)) if upper.size else 1.0
    return bg, sigma


def create_mask(
    image: np.ndarray,
    morphology_kernel_size: int = 7,
    sigma: float = 2.0,
    k_sigma: float = 6.0,
    min_offset: float = 3.0,
    texture_ksize: int = 7,
    texture_thresh: float = 3.0,
    min_area_frac: float = 5e-4,
) -> np.ndarray:
    """Tissue mask (uint8, 0/255) for dark/pale tissue on a bright background.

    Two cues, OR-ed:
      * darkness: smoothed intensity below (background - max(k_sigma*noise, min_offset)),
        so thresholds scale with the image's own noise and catch pale tissue.
      * texture : local std well above the background's, to catch pale but textured tissue.
    Anything brighter than the background (scratches, resin lines, debris) is never tissue.
    Accepts 8- or 16-bit input; all thresholds refer to the 0-255 scale.
    """
    img = _to_float_255(image)
    smooth = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)

    bg, noise = estimate_background(smooth)
    offset = max(k_sigma * noise, min_offset)
    dark = smooth < (bg - offset)

    k = (texture_ksize, texture_ksize)
    mean = cv2.blur(smooth, k)
    std = np.sqrt(np.maximum(cv2.blur(smooth * smooth, k) - mean * mean, 0.0))
    bg_std = float(np.median(std[smooth >= bg - noise]))      # texture of the empty background
    textured = (std > bg_std + texture_thresh) & (smooth <= bg)

    mask = (dark | textured).astype(np.uint8) * 255

    ksize = morphology_kernel_size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # drop tiny components, fill interior holes
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(50, int(min_area_frac * mask.size))
    keep = np.zeros(n, bool); keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    mask = (keep[labels].astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)

    logger.debug("mask: bg=%.1f noise=%.2f offset=%.2f tissue=%.3f", bg, noise, offset, (mask > 0).mean())
    return mask


def mask_stats(image: np.ndarray, mask: np.ndarray) -> dict:
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigmaX=2.0)
    bg, noise = estimate_background(smooth)
    tissue_fraction = float((mask > 0).mean())
    return {"bg_level": bg, "noise": noise, "tissue_fraction": tissue_fraction}
