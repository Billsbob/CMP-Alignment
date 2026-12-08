from pathlib import Path
from probe_atlas.manifest import load_manifest
from probe_atlas.imageio import read_image, resample_to_um_per_px
from probe_atlas.mask import create_mask
from probe_atlas.overlay import save_overlay

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "overlays"

df = load_manifest(ROOT / "data" / "manifest.csv")
for _, row in df.iterrows():
    img = read_image(DATA / row["file"])
    img = resample_to_um_per_px(img, float(row["um_per_px"]), 2.0)
    mask = create_mask(img)
    save_overlay(img, mask, OUT / f"{row['image_id']}.png")
    print(row["image_id"], "->", OUT / f"{row['image_id']}.png")