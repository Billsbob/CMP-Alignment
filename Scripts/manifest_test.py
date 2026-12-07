from pathlib import Path
from probe_atlas.manifest import load_manifest
from probe_atlas.overview_table import build_overview_table, save_table

df = load_manifest(Path("data/manifest.csv")).head(5)
feats, fails = build_overview_table(df, Path("data/raw"), target_um_per_px=2.0)
save_table(feats, Path("outputs/overview_features.csv"))
print(feats.round(3).to_string()); print(fails)