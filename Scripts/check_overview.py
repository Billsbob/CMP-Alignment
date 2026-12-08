from pathlib import Path
from probe_atlas.manifest import load_manifest, find_missing_files
from probe_atlas.overview_table import build_overview_table, save_table

ROOT = Path(__file__).resolve().parents[1]      # the project folder (this script is in ROOT\Scripts)
DATA = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.csv"
OUT = ROOT / "outputs" / "overview_features.csv"
print("Looking for images in:", DATA)

df = load_manifest(MANIFEST)
missing = find_missing_files(df, DATA)
if missing:
    raise SystemExit("Missing files:\n  " + "\n  ".join(missing))

feats, fails = build_overview_table(df, DATA, target_um_per_px=2.0)
save_table(feats, OUT)
print(feats.round(3).to_string())
print(fails)