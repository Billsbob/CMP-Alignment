import cv2
import numpy as np


def _fit_lsq(p):
    x, y = p[:, 0], p[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    c, *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    return float(c[0]), float(c[1]), float(np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 1e-9)))


def fit_well_circle(wall: np.ndarray, analysis_side: int = 1200, min_arc_deg: float = 40.0,
                    max_rms_frac: float = 0.005, min_inlier_frac: float = 0.6, seed: int = 0) -> dict:
    """Fit a circle to the inner edge of a wall mask (uint8 0/255, e.g. from find_walls).

    Returns a dict: ok (bool), reason (str), cx, cy, r (in the pixel units of `wall`), arc_deg, rms,
    inlier_frac. ok is False when too few edge points exist, the visible arc is shorter than min_arc_deg,
    the fit is rough (rms > max_rms_frac * long side), or fewer than min_inlier_frac of points fit.
    Nothing is excluded here; this only measures.
    """
    if wall.ndim != 2:
        raise ValueError("wall must be 2-D")
    H, W = wall.shape
    out = {"ok": False, "reason": "", "cx": np.nan, "cy": np.nan, "r": np.nan, "arc_deg": 0.0, "rms": np.nan, "inlier_frac": 0.0}
    s = min(1.0, analysis_side / max(H, W))
    w2 = cv2.resize(wall, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_NEAREST) if s < 1 else wall
    h, w = w2.shape
    m = w2 > 0
    edge = m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ys, xs = np.nonzero(edge)
    keep = (xs > 3) & (ys > 3) & (xs < w - 4) & (ys < h - 4)
    pts = np.c_[xs[keep], ys[keep]].astype(float)
    if len(pts) < 50:
        out["reason"] = "too few edge points"
        return out
    rng = np.random.default_rng(seed)
    if len(pts) > 4000:
        pts = pts[rng.choice(len(pts), 4000, replace=False)]
    tol = 0.008 * max(h, w)
    best = None
    for _ in range(600):
        smp = pts[rng.choice(len(pts), 3, replace=False)]
        try:
            cx, cy, r = _fit_lsq(smp)
        except Exception:
            continue
        if not np.isfinite(r) or r > 1e5:
            continue
        inl = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 20:
        out["reason"] = "no circle found"
        return out
    cx, cy, r = _fit_lsq(pts[best])
    d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r
    inl = np.abs(d) < tol
    cx, cy, r = _fit_lsq(pts[inl])
    d = np.hypot(pts[inl, 0] - cx, pts[inl, 1] - cy) - r
    ang = np.degrees(np.arctan2(pts[inl, 1] - cy, pts[inl, 0] - cx))
    arc = float((np.histogram(ang, bins=36, range=(-180, 180))[0] > 0).sum() * 10)
    rms = float(np.sqrt(np.mean(d ** 2)))
    out.update(cx=cx / s, cy=cy / s, r=r / s, arc_deg=arc, rms=rms / s, inlier_frac=float(inl.mean()))
    if arc < min_arc_deg:
        out["reason"] = f"arc too short ({arc:.0f} deg)"
    elif rms > max_rms_frac * max(h, w):
        out["reason"] = "edge too rough"
    elif out["inlier_frac"] < min_inlier_frac:
        out["reason"] = "too few points fit the circle"
    else:
        out["ok"] = True
        out["reason"] = "ok"
    return out