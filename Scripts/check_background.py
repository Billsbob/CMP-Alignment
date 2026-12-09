from pathlib import Path
import cv2, numpy as np
from probe_atlas.manifest import load_manifest
from probe_atlas.imageio import read_image, resample_to_um_per_px
from probe_atlas.mask import create_mask

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
df = load_manifest(ROOT / "data" / "manifest.csv")
N = 6
for _, row in df.iterrows():
    img = resample_to_um_per_px(read_image(DATA / row["file"]), float(row["um_per_px"]), 2.0)
    mask = create_mask(img)
    far = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) == 0
    H, W = img.shape
    vals, lines = [], []
    for r in range(N):
        cells = []
        for c in range(N):
            sl = (slice(r * H // N, (r + 1) * H // N), slice(c * W // N, (c + 1) * W // N))
            v = img[sl][far[sl]]
            if v.size >= 1500:
                m = float(np.median(v)); vals.append(m); cells.append(f"{m:5.1f}")
            else:
                cells.append("  ---")
        lines.append("   " + "  ".join(cells))
    print(f"\n{row['image_id']}  (background far from tissue: {far.mean():.0%})")
    print("\n".join(lines))
    print(f"   range = {max(vals) - min(vals):.1f} gray levels over {len(vals)} blocks" if vals
          else "   not enough background to measure")