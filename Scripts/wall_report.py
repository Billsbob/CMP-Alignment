from pathlib import Path
import numpy as np
import pandas as pd
from probe_atlas.manifest import load_manifest
from probe_atlas.imageio import read_image, resample_to_um_per_px
from probe_atlas.mask import create_mask, mask_stats
from probe_atlas.walls import find_walls
from probe_atlas.overlay import save_overlay

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "wall_check"
OUT.mkdir(parents=True, exist_ok=True)

df = load_manifest(ROOT / "data" / "manifest.csv")
rows = []
for _, row in df.iterrows():
    img = resample_to_um_per_px(read_image(DATA / row["file"]), float(row["um_per_px"]), 2.0)
    mask = create_mask(img)
    bg = mask_stats(img, mask)["bg_level"]
    walls = find_walls(img, bg)
    from probe_atlas.wellfit import fit_well_circle  # (put this import at the top)
    fit = fit_well_circle(walls)
    removed = (((mask > 0) & (walls > 0)).astype(np.uint8)) * 255
    save_overlay(img, mask, OUT / f"{row['image_id']}.png", flagged=removed)
    rows.append({"image_id": row["image_id"], "circle_ok": fit["ok"], "circle_reason": fit["reason"], "arc_deg": fit["arc_deg"],
"r_mm": fit["r"] * 2.0 / 1000.0,      # 2.0 = the target um/px used above
                 "wall_fraction_of_mask_removed": float((removed > 0).sum() / max((mask > 0).sum(), 1)), })
    print(rows[-1])
pd.DataFrame(rows).to_csv(OUT / "wall_report.csv", index=False)
