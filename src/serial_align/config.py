from pydantic import BaseModel
from typing import List, Optional
from pathlib import Path

class SectionMetadata(BaseModel):
    filename: str
    series: str
    mag: str
    section_index: int
    probe: str
    pixel_size_um: float

class DatasetConfig(BaseModel):
    raw_data_dir: Path
    processed_data_dir: Path
    metadata_path: Path
    target_pixel_size_um: float
    pyramid_levels: List[int] = [1, 2, 4, 8, 16]
    mask_threshold: float = 0.0 # 0 for Otsu
    morphology_kernel_size: int = 15
