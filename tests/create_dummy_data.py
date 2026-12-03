import numpy as np
import tifffile
from pathlib import Path
import pandas as pd
import cv2

def create_dummy_data(raw_dir: Path, metadata_path: Path):
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    # Create 3 sections with different rotations
    filenames = ["5738_24_EAK_20x_01_E.tif", "5738_24_EAK_20x_02_TT.tif", "5738_24_EAK_20x_03_E.tif"]
    metadata_rows = []
    
    base_img = np.ones((512, 512), dtype=np.uint8) * 240
    # Add an asymmetrical "tissue"
    cv2.rectangle(base_img, (200, 200), (350, 300), 50, -1)
    cv2.circle(base_img, (200, 200), 30, 50, -1)

    rotations = [0, 10, -5]
    translations = [(0, 0), (10, -5), (-5, 10)]

    for i, (fname, rot, trans) in enumerate(zip(filenames, rotations, translations)):
        M = cv2.getRotationMatrix2D((256, 256), rot, 1.0)
        M[0, 2] += trans[0]
        M[1, 2] += trans[1]
        img = cv2.warpAffine(base_img, M, (512, 512), borderValue=240)
        
        tifffile.imwrite(raw_dir / fname, img)
        metadata_rows.append({"filename": fname, "pixel_size_um": 0.1})
        
    df = pd.DataFrame(metadata_rows)
    df.to_csv(metadata_path, index=False)

if __name__ == "__main__":
    create_dummy_data(Path("data/raw"), Path("data/metadata.csv"))
