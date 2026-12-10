import cv2
import numpy as np


def find_walls(image: np.ndarray, bg_level: float, analysis_side: int = 1200, dark_ratio: float = 0.6,
               grad_max: float = 18.0, min_smooth_frac: float = 0.3, min_area_frac: float = 0.003,
               halo_frac: float = 0.03, halo_ratio: float = 0.9) -> np.ndarray:
    """Return a uint8 0/255 mask (same shape as image) of well-wall regions.

    A very dark blob (smoothed gray < dark_ratio * bg_level) is a wall when it touches the image border,
    is at least min_area_frac of the image, and at least min_smooth_frac of its pixels are smooth at fine
    scale (out of focus). Even very dark tissue is rough at fine scale, so it does not qualify.
    Only the smooth pixels of a wall blob are removed, so tissue touching a wall is kept.
    Analysis runs on a copy whose longest side is analysis_side px, so thresholds are size independent.
    """
    if image.ndim != 2:
        raise ValueError("image must be 2-D")
    if bg_level <= 0:
        raise ValueError("bg_level must be > 0")
    H, W = image.shape
    s = min(1.0, analysis_side / max(H, W))
    small = cv2.resize(image, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else image
    h, w = small.shape
    sm = cv2.GaussianBlur(small, (0, 0), 3.0)
    g15 = cv2.GaussianBlur(small, (0, 0), 1.5)
    grad = np.hypot(cv2.Sobel(g15, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g15, cv2.CV_32F, 0, 1, ksize=3))
    smooth = cv2.blur(grad, (15, 15)) < grad_max
    n, lab, st, _ = cv2.connectedComponentsWithStats((sm < dark_ratio * bg_level).astype(np.uint8), connectivity=8)
    core = np.zeros((h, w), np.uint8)
    for i in range(1, n):
        x, y, bw, bh, a = (int(v) for v in st[i])
        if a < min_area_frac * h * w or not (x == 0 or y == 0 or x + bw >= w or y + bh >= h):
            continue
        comp = lab == i
        if float(smooth[comp].mean()) >= min_smooth_frac:
            core[comp & smooth] = 1
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # keep only smooth pieces that themselves touch the border (tissue linked to a wall does not)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    core = np.zeros((h, w), np.uint8)
    for j in range(1, n2):
        x, y, bw, bh, a = (int(v) for v in st2[j])
        if a >= min_area_frac * h * w * 0.25 and (x == 0 or y == 0 or x + bw >= w or y + bh >= h):
            core[lab2 == j] = 1
    if not core.any():
        return np.zeros((H, W), np.uint8)
    r = max(3, int(halo_frac * max(h, w)))
    grown = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    wall = ((grown > 0) & (sm < halo_ratio * bg_level)).astype(np.uint8) * 255
    return cv2.resize(wall, (W, H), interpolation=cv2.INTER_NEAREST)
