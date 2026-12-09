import cv2
import numpy as np


def find_wall_candidates(image: np.ndarray, mask: np.ndarray, min_area_frac: float = 0.002,
                         max_area_ratio: float = 0.25, darker_ratio: float = 0.8):
    """Flag mask pieces that look like well walls. Returns (flagged_mask uint8 0/255, list of dicts).
    A piece is flagged when ALL hold: it touches the image border; it is not the largest piece and its
    area is under max_area_ratio * the largest piece's area; its mean gray is below darker_ratio * the
    largest piece's mean gray. Nothing is removed here."""
    if image.shape != mask.shape:
        raise ValueError("image and mask must have the same shape")
    H, W = mask.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    flagged = np.zeros((H, W), np.uint8)
    if n <= 1:
        return flagged, []
    kernel = np.ones((9, 9), np.uint8)
    pieces = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if a < min_area_frac * H * W:
            continue
        comp = lab == i
        inner = cv2.erode(comp.astype(np.uint8), kernel).astype(bool)
        region = inner if inner.sum() >= 50 else comp
        pieces.append({"label": i, "area": a, "touches_border": x == 0 or y == 0 or x + w >= W or y + h >= H,
                       "mean_gray": float(image[region].mean())})
    if not pieces:
        return flagged, []
    ref = max(pieces, key=lambda p: p["area"])
    out = []
    for p in pieces:
        p["flagged"] = bool(p is not ref and p["touches_border"] and p["area"] < max_area_ratio * ref["area"]
                            and p["mean_gray"] < darker_ratio * ref["mean_gray"])
        if p["flagged"]:
            flagged[lab == p["label"]] = 255
        out.append({k: p[k] for k in ("area", "touches_border", "mean_gray", "flagged")})
    return flagged, out
