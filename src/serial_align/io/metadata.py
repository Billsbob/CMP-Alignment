import re
import toml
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
        "bloc": groups["bloc"],
        "slide": int(groups["slide"]),
        "initials": groups["initials"],
        "objective": groups["objective"].lower(),
        "well": int(groups["well"]),
        "probe": groups["probe"]
    }

def get_um_per_px(objective: str, config_path: Path = Path("default.toml")) -> float:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    config = toml.load(config_path)
    scales = config.get("scales", {})
    if objective not in scales:
        raise ValueError(f"Objective '{objective}' not found in [scales] table of {config_path}")
    
    return float(scales[objective])

def scan_directory(data_dir: Path, config_path: Path = Path("default.toml")) -> pd.DataFrame:
    """
    Walks data_dir, parses every .tif, and collects metadata.
    index = ordering by (slide, well) -- assumption: this defines the section order.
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
                "series": parsed["bloc"],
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
        return pd.DataFrame(columns=["section_id", "file", "series", "index", "probe", "um_per_px"])

    # index = ordering by (slide, well)
    # We group by series to calculate index within each series
    df = df.sort_values(["series", "slide", "well"])
    df["index"] = df.groupby("series").cumcount()
    
    # section_id = {series}_{index:03d}
    df["section_id"] = df.apply(lambda row: f"{row['series']}_{row['index']:03d}", axis=1)
    
    return df[["section_id", "file", "series", "index", "probe", "um_per_px"]]

def load_metadata(metadata_path: Path) -> List[Any]:
    from ..config import SectionMetadata
    df = pd.read_csv(metadata_path)
    metadata_list = []
    for _, row in df.iterrows():
        # Map back to what SectionMetadata expects if needed
        # SectionMetadata(filename, series, mag, section_index, probe, pixel_size_um)
        # Our CSV has: section_id, file, series, index, probe, um_per_px
        metadata_list.append(SectionMetadata(
            filename=row['file'],
            series=str(row['series']),
            mag="", # We don't have mag in new format, or we can use um_per_px
            section_index=int(row['index']),
            probe=row['probe'],
            pixel_size_um=row['um_per_px']
        ))
    return metadata_list

def merge_metadata(new_df: pd.DataFrame, existing_csv: Path) -> pd.DataFrame:
    if not existing_csv.exists():
        return new_df
    
    old_df = pd.read_csv(existing_csv)
    
    # Merge on 'file' as the unique identifier
    # We want to keep existing manual edits if 'file' matches.
    
    # Identify differences for reporting
    merged = pd.merge(old_df, new_df, on="file", how="outer", suffixes=("_old", "_new"), indicator=True)
    
    changed = merged[merged["_merge"] == "both"]
    # Check if any columns (other than file) differ
    cols_to_check = ["series", "index", "probe", "um_per_px", "section_id"]
    for col in cols_to_check:
        # Avoid false positives due to type differences (e.g. float vs int from CSV loading)
        def normalize(v):
            if pd.isna(v): return "nan"
            try:
                # If it's a number, try to convert to float then to a clean string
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

    # Use old values where available, otherwise use new values
    final_df = old_df.copy()
    
    # Add new files
    new_files = new_df[~new_df["file"].isin(old_df["file"])]
    if not new_files.empty:
        final_df = pd.concat([final_df, new_files], ignore_index=True)
        print(f"Added {len(new_files)} new files to metadata.")
        
    return final_df
