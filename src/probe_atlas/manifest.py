import pandas as pd
from pathlib import Path
import numpy as np

def load_manifest(csv_path: Path) -> pd.DataFrame:
    required_cols = [
        "image_id", "file", "species", "condition", 
        "tissue", "probe", "um_per_px", "source_type", "batch"
    ]
    
    df = pd.read_csv(csv_path)
    
    # Check for missing required columns
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Strip whitespace on all string columns
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype(str).str.strip()
            
    # Check for empty values in required columns
    for col in required_cols:
        if df[col].isnull().any() or (df[col].dtype == object and (df[col] == "").any()):
            raise ValueError(f"Empty values found in required column: {col}")
            
    # Check for duplicate image_id
    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id found")
        
    # Check um_per_px
    try:
        df["um_per_px"] = pd.to_numeric(df["um_per_px"])
    except (ValueError, TypeError):
        raise ValueError("um_per_px must be a number")
        
    if (df["um_per_px"] <= 0).any():
        raise ValueError("um_per_px must be > 0")
        
    # Check source_type
    valid_source_types = {"raw16", "fiji8", "photomerge"}
    invalid_source_types = set(df["source_type"].unique()) - valid_source_types
    if invalid_source_types:
        raise ValueError(f"Invalid source_type values: {invalid_source_types}")
        
    return df

def find_missing_files(df: pd.DataFrame, data_dir: Path) -> list[str]:
    missing_files = []
    for filename in df["file"]:
        if not (data_dir / filename).exists():
            missing_files.append(filename)
    return missing_files
