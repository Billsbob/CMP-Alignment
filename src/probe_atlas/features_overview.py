import numpy as np
import cv2
from .mask import mask_stats

FEATURE_NAMES = [
    "tissue_fraction", "tissue_area_mm2", "bg_level", "bg_noise", "od_mean", "od_std",
    "od_p5", "od_p25", "od_p50", "od_p75", "od_p95", "texture", "n_pieces", "largest_piece_fraction"
]

def overview_features(image: np.ndarray, mask: np.ndarray, um_per_px: float) -> dict:
    if image.shape != mask.shape:
        raise ValueError("Image and mask must have the same shape.")
    
    if not np.any(mask > 0):
        raise ValueError("empty mask")
    
    stats = mask_stats(image, mask)
    bg = stats["bg_level"]
    inside = mask > 0
    
    # od = -log10(clip(image, 1, bg) / bg)
    od = -np.log10(np.clip(image, 1.0, bg) / bg)
    od_inside = od[inside]
    
    # tissue_area_mm2 = inside.sum() * (um_per_px / 1000.0) ** 2
    tissue_area_mm2 = float(np.sum(inside) * (um_per_px / 1000.0) ** 2)
    
    # texture = mean of the Sobel gradient magnitude inside the mask, computed on
    # cv2.GaussianBlur(image, (0,0), 1.0) using cv2.Sobel dx=1,dy=0,ksize=3 and dx=0,dy=1,ksize=3,
    # magnitude = sqrt(gx**2 + gy**2)
    blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx**2 + gy**2)
    texture = float(np.mean(magnitude[inside]))
    
    # n_pieces = number of 8-connected components of the mask (cv2.connectedComponents, label 0 excluded)
    n_labels, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    n_pieces = n_labels - 1
    
    # largest_piece_fraction = largest component pixel count / inside.sum()
    if n_pieces > 0:
        counts = np.bincount(labels.flatten())
        largest_piece_count = np.max(counts[1:])
        largest_piece_fraction = float(largest_piece_count / np.sum(inside))
    else:
        largest_piece_fraction = 0.0

    od_percentiles = np.percentile(od_inside, [5, 25, 50, 75, 95])

    results = {
        "tissue_fraction": float(stats["tissue_fraction"]),
        "tissue_area_mm2": tissue_area_mm2,
        "bg_level": float(stats["bg_level"]),
        "bg_noise": float(stats["noise"]),
        "od_mean": float(np.mean(od_inside)),
        "od_std": float(np.std(od_inside)),
        "od_p5": float(od_percentiles[0]),
        "od_p25": float(od_percentiles[1]),
        "od_p50": float(od_percentiles[2]),
        "od_p75": float(od_percentiles[3]),
        "od_p95": float(od_percentiles[4]),
        "texture": texture,
        "n_pieces": float(n_pieces),
        "largest_piece_fraction": largest_piece_fraction
    }
    
    return results
