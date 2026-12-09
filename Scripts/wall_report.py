from pathlib import Path
import pandas as pd
from probe_atlas.manifest import load_manifest
from probe_atlas.imageio import read_image, resample_to_um_per_px
from probe_atlas.mask import create_mask
from probe_atlas.walls import find_wall_candidates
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
    flagged, info = find_wall_candidates(img, mask)
    save_overlay(img, mask, OUT / f"{row['image_id']}.png", flagged=flagged)
    rows.append({"image_id": row["image_id"], "n_pieces": len(info),
                 "n_flagged": sum(p["flagged"] for p in info),
                 "flagged_area_fraction": float((flagged > 0).sum() / max((mask > 0).sum(), 1))})
    print(rows[-1])
pd.DataFrame(rows).to_csv(OUT / "wall_report.csv", index=False)
