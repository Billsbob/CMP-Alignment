import numpy as np
import tifffile
from pathlib import Path
import pandas as pd
import cv2

def create_dummy_data(raw_dir: Path, metadata_path: Path):
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    # Create 3 sections with different rotations
    # Pattern: {bloc}_{slide}[_{initials}]_{objective}_{well}_{probe}.tif
    filenames = ["5738_24_20x_01_E.tif", "5738_24_20x_02_TT.tif", "5738_24_20x_03_E.tif"]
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
        
        # Parse logic to generate metadata row
        # 5738_24_20x_01_E.tif -> series=5738, slide=24, objective=20x, well=1, probe=E
        parts = fname.replace(".tif", "").split("_")
        series = parts[0]
        slide = int(parts[1])
        well = int(parts[3])
        probe = parts[4]
        index = slide * 100 + well
        section_id = f"{series}_{index:05d}"
        
        metadata_rows.append({
            "section_id": section_id,
            "file": fname,
            "series": series,
            "slide": slide,
            "well": well,
            "index": index,
            "probe": probe,
            "um_per_px": 0.5
        })
        
    df = pd.DataFrame(metadata_rows)
    df.to_csv(metadata_path, index=False)

if __name__ == "__main__":
    create_dummy_data(Path("data/raw"), Path("data/metadata.csv"))
