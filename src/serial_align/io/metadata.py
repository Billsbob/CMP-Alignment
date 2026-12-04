import re
import tomllib
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any

# Filename pattern: {bloc}_{slide}[_{initials}]_{objective}_{well}_{probe}.tif
# initials optional; objective like "20x"; well zero-padded integer; probe alphanumeric.
FILENAME_REGEX = re.compile(
    r"^(?P<bloc>\d+)_"
    r"(?P<slide>\d+)_"
    r"(?:(?P<initials>[a-zA-Z]+)_)?"
    r"(?P<objective>\d+[xX])_"
    r"(?P<well>\d+)_"
    r"(?P<probe>[a-zA-Z0-9]+)"
    r"\.tiff?$",
    re.IGNORECASE
)

def parse_filename(filename: str) -> Dict[str, Any]:
    """
    Parses filenames according to the pattern:
    {bloc}_{slide}[_{initials}]_{objective}_{well}_{probe}.tif

    Example: 5738_24_20x_03_E.tif -> bloc=5738, slide=24, objective=20x, well=3, probe=E
    """
    match = FILENAME_REGEX.match(filename)
    if not match:
        raise ValueError(f"Could not parse filename: {filename}")
    
    groups = match.groupdict()
    return {
        "series": groups["bloc"],
        "slide": int(groups["slide"]),
        "initials": groups["initials"],
        "objective": groups["objective"].lower(),
        "well": int(groups["well"]),
        "probe": groups["probe"]
    }

def get_um_per_px(objective: str, config_path: Path = Path("default.toml")) -> float:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "rb") as f:
        config = tomllib.load(f)
    scales = config.get("scales", {})
    if objective not in scales:
        raise ValueError(f"Objective '{objective}' not found in [scales] table of {config_path}")
    
    return float(scales[objective])

def scan_directory(data_dir: Path, config_path: Path = Path("default.toml")) -> pd.DataFrame:
    """
    Walks data_dir, parses every .tif, and collects metadata.
    index is derived from (slide, well) to preserve gaps.
    """
    records = []
    unparseable = []
    
    for file_path in data_dir.rglob("*"):
        if file_path.suffix.lower() not in [".tif", ".tiff"]:
            continue
            
        try:
            parsed = parse_filename(file_path.name)
            um_per_px = get_um_per_px(parsed["objective"], config_path)
            
            records.append({
                "file": file_path.name,
                "series": parsed["series"],
                "slide": parsed["slide"],
                "well": parsed["well"],
                "probe": parsed["probe"],
                "um_per_px": um_per_px
            })
        except ValueError as e:
            unparseable.append(file_path.name)
            
    if unparseable:
        print("Unparseable filenames found:")
        for name in unparseable:
            print(f"  {name}")
        import sys
        sys.exit(1)

    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=["section_id", "file", "series", "slide", "well", "index", "probe", "um_per_px"])

    # index = derive from (slide, well) to preserve gaps
    # Assumption: slide is 1-indexed, well is 1-indexed, max 100 wells per slide
    # Or more simply: we can use (slide * 100 + well) or similar if we want a unique integer that preserves ordering and gaps.
    # The requirement says "derive from slide/well, don't use cumcount".
    # Let's use: index = (slide - min_slide) * 100 + well (approximate)
    # Actually, a common way to have a "global" index for serial sections is just slide * 100 + well if they are consistent.
    
    df["index"] = df["slide"] * 100 + df["well"]
    
    df = df.sort_values(["series", "index"])
    
    # section_id = {series}_{index:05d} (using 5 digits to be safe)
    df["section_id"] = df.apply(lambda row: f"{row['series']}_{row['index']:05d}", axis=1)
    
    return df[["section_id", "file", "series", "slide", "well", "index", "probe", "um_per_px"]]

def load_metadata(metadata_path: Path) -> List[Any]:
    from ..config import SectionMetadata
    df = pd.read_csv(metadata_path)
    metadata_list = []
    for _, row in df.iterrows():
        metadata_list.append(SectionMetadata(
            section_id=str(row['section_id']),
            file=row['file'],
            series=str(row['series']),
            slide=int(row['slide']),
            well=int(row['well']),
            index=int(row['index']),
            probe=row['probe'],
            um_per_px=row['um_per_px']
        ))
    return metadata_list

def merge_metadata(new_df: pd.DataFrame, existing_csv: Path) -> pd.DataFrame:
    if not existing_csv.exists():
        return new_df
    
    old_df = pd.read_csv(existing_csv)
    
    # Merge on 'file' as the unique identifier
    merged = pd.merge(old_df, new_df, on="file", how="outer", suffixes=("_old", "_new"), indicator=True)
    
    changed = merged[merged["_merge"] == "both"]
    cols_to_check = ["section_id", "series", "slide", "well", "index", "probe", "um_per_px"]
    for col in cols_to_check:
        def normalize(v):
            if pd.isna(v): return "nan"
            try:
                f = float(v)
                if f.is_integer():
                    return str(int(f))
                return str(f)
            except (ValueError, TypeError):
                return str(v)

        old_vals = changed[f"{col}_old"].apply(normalize)
        new_vals = changed[f"{col}_new"].apply(normalize)
        
        diff = changed[old_vals != new_vals]
        if not diff.empty:
            print(f"Reporting differences in column '{col}':")
            for _, row in diff.iterrows():
                print(f"  File: {row['file']}, Old: {row[f'{col}_old']}, New: {row[f'{col}_new']}")

    final_df = old_df.copy()
    new_files = new_df[~new_df["file"].isin(old_df["file"])]
    if not new_files.empty:
        final_df = pd.concat([final_df, new_files], ignore_index=True)
        print(f"Added {len(new_files)} new files to metadata.")
        
    return final_df
