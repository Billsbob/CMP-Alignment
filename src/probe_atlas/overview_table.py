import pandas as pd
from pathlib import Path
from .imageio import read_image_with_info, resample_to_um_per_px
from .mask import create_mask
from .features_overview import overview_features, FEATURE_NAMES

def build_overview_table(manifest: pd.DataFrame, data_dir: Path, target_um_per_px: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    features_list = []
    failures_list = []
    
    for _, row in manifest.iterrows():
        image_id = row.image_id
        try:
            # a. read
            stage = "read"
            img, info = read_image_with_info(data_dir / row.file)
            
            # b. resample
            stage = "resample"
            img = resample_to_um_per_px(img, row.um_per_px, target_um_per_px)
            
            # c. mask
            stage = "mask"
            mask = create_mask(img)
            
            # d. features
            stage = "features"
            feats = overview_features(img, mask, target_um_per_px)
            
            features_list.append({
                "image_id": image_id,
                "original_dtype": info["original_dtype"],
                "bits_per_channel": info["bits_per_channel"],
                "n_channels": info["n_channels"],
                **feats
            })
            print(f"{image_id} ok")
            
        except Exception as e:
            failures_list.append({"image_id": image_id, "stage": stage, "error": str(e)})
            print(f"{image_id} FAILED {stage}")
            
    features_df = pd.DataFrame(features_list)
    cols = ["image_id", "original_dtype", "bits_per_channel", "n_channels"] + FEATURE_NAMES
    if features_df.empty:
        features_df = pd.DataFrame(columns=cols)
    else:
        # Ensure column order
        features_df = features_df[cols]
        
    failures_df = pd.DataFrame(failures_list)
    if failures_df.empty:
        failures_df = pd.DataFrame(columns=["image_id", "stage", "error"])
    else:
        failures_df = failures_df[["image_id", "stage", "error"]]
        
    return features_df, failures_df

def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
