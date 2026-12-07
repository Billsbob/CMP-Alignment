import pandas as pd
from pathlib import Path
import numpy as np

def load_manifest(csv_path: Path) -> pd.DataFrame:
    required_cols = [
        "file", "species", "tissue", "probe", "um_per_px"
    ]
    optional_cols = {
        "image_id": None,
        "condition": "unknown",
        "source_type": "unknown",
        "batch": "unknown",
        "notes": ""
    }
    
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    
    # Strip whitespace on all columns
    for col in df.columns:
        df[col] = df[col].str.strip()
    
    # Add missing optional columns
    for col, default_val in optional_cols.items():
        if col not in df.columns:
            df[col] = default_val
    
    # Check for missing required columns
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
            
    # Fill missing/empty values in optional columns
    for col, default_val in optional_cols.items():
        mask = (df[col] == "") | (df[col].isna())
        if col == "image_id":
            # For image_id, if empty, use Path(file).stem
            df.loc[mask, "image_id"] = df.loc[mask, "file"].apply(lambda x: Path(str(x)).stem)
        else:
            df.loc[mask, col] = default_val

    # Check for empty values in required columns
    for col in required_cols:
        if (df[col] == "").any():
            raise ValueError(f"Empty values found in required column: {col}")

    # Check for duplicate image_id
    duplicates = df["image_id"][df["image_id"].duplicated()]
    if not duplicates.empty:
        raise ValueError(f"Duplicate image_id found: {duplicates.unique().tolist()}")
        
    # Convert um_per_px last
    try:
        df["um_per_px"] = pd.to_numeric(df["um_per_px"], errors="raise")
    except ValueError as e:
        # Find the first value that failed to convert
        for val in df["um_per_px"]:
            try:
                pd.to_numeric(val, errors="raise")
            except ValueError:
                raise ValueError(f"um_per_px must be a number, got: {val}") from None
        raise ValueError(f"um_per_px must be a number: {str(e)}")
        
    if (df["um_per_px"] <= 0).any():
        raise ValueError("um_per_px must be > 0")
        
    return df

def find_missing_files(df: pd.DataFrame, data_dir: Path) -> list[str]:
    missing_files = []
    for filename in df["file"]:
        if not (data_dir / filename).exists():
            missing_files.append(filename)
    return missing_files
