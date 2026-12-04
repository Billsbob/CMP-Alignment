import typer
from pathlib import Path
import logging
import numpy as np
import cv2

from .config import DatasetConfig, SectionMetadata
from .io.metadata import scan_directory, merge_metadata, parse_filename, load_metadata
from .io.zarr_io import read_tiff, write_zarr_pyramid, load_zarr_level
from .preprocess.rescale import rescale_to_pixel_size
from .preprocess.masking import create_mask
from .viz.debug import save_mask_debug
from .baseline.registration import register_pair_full

app = typer.Typer()
logging.basicConfig(level=logging.INFO)

@app.command()
def scan(
    data_dir: Path = typer.Option(..., help="Directory with raw TIFF files"),
    metadata_csv: Path = typer.Option("configs/metadata.csv", help="Path to output metadata CSV"),
    config: Path = typer.Option("default.toml", help="Path to config TOML with [scales]")
):
    """
    Walks data_dir, parses filenames, and writes/merges metadata.csv.
    """
    new_metadata = scan_directory(data_dir, config)
    final_metadata = merge_metadata(new_metadata, metadata_csv)
    
    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    final_metadata.to_csv(metadata_csv, index=False)
    logging.info(f"Metadata written to {metadata_csv}")

@app.command()
def ingest(
    raw_dir: Path = typer.Option(..., help="Directory with raw TIFF files"),
    metadata_csv: Path = typer.Option(..., help="Path to metadata CSV"),
    output_dir: Path = typer.Option(..., help="Directory for processed Zarr files"),
    pixel_size: float = typer.Option(None, help="Target pixel size in um (defaults to native if None or < native)")
):
    metadata_list = load_metadata(metadata_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for meta in metadata_list:
        # Try to find the file in raw_dir
        input_path = raw_dir / meta.file
        if not input_path.exists():
            logging.warning(f"File {meta.file} not found in {raw_dir}. Skipping.")
            continue
        
        output_zarr_path = output_dir / f"{meta.section_id}.zarr"
        
        logging.info(f"Ingesting {input_path.name} as {meta.section_id}...")
        image = read_tiff(input_path)
        source_dtype = str(image.dtype)
        
        # Normalise bit depth to 0-255 scale
        img_min = image.min()
        img_max = image.max()
        if img_max > img_min:
            image = (image.astype(np.float32) - img_min) / (img_max - img_min) * 255.0
        else:
            image = image.astype(np.float32)
        image = image.astype(np.uint8)

        target_ps = pixel_size if pixel_size is not None else meta.um_per_px
        if target_ps < meta.um_per_px:
            logging.warning(f"Target pixel size {target_ps} is smaller than native {meta.um_per_px}. Using native.")
            target_ps = meta.um_per_px
        
        image = rescale_to_pixel_size(image, meta.um_per_px, target_ps)
        
        pyramid_levels = [1, 2, 4, 8, 16]
        write_zarr_pyramid(image, output_zarr_path, pyramid_levels, source_dtype)

@app.command()
def mask(
    processed_dir: Path = typer.Option(..., help="Directory with processed Zarr files"),
    output_dir: Path = typer.Option(..., help="Directory for masks"),
    debug_dir: Path = typer.Option(None, help="Directory for debug visualizations"),
    threshold: float = typer.Option(0.0, help="Fixed threshold (0 for Otsu)"),
    kernel_size: int = typer.Option(15, help="Morphology kernel size")
):
    config = DatasetConfig(
        raw_data_dir=Path("."), # Not used here
        processed_data_dir=processed_dir,
        metadata_path=Path("."), # Not used here
        target_pixel_size_um=0.1,
        mask_threshold=threshold,
        morphology_kernel_size=kernel_size
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)
        
    for zarr_file in processed_dir.glob("*.zarr"):
        # Use level 4 for masking
        try:
            image = load_zarr_level(zarr_file, "4")
        except:
            image = load_zarr_level(zarr_file, "1") # Fallback
            
        mask_img = create_mask(image, config)
        mask_path = output_dir / f"{zarr_file.stem}_mask.png"
        cv2.imwrite(str(mask_path), mask_img)
        
        if debug_dir:
            save_mask_debug(image, mask_img, debug_dir / f"{zarr_file.stem}_debug.png")

@app.command()
def register_baseline(
    processed_dir: Path = typer.Option(..., help="Directory with processed Zarr files"),
    metadata_csv: Path = typer.Option(..., help="Path to metadata CSV"),
    output_dir: Path = typer.Option(..., help="Directory for aligned images"),
    series: str = typer.Option(..., help="Series ID to register (e.g. 5738)"),
    level: int = typer.Option(8, help="Pyramid level to use for registration"),
    neighbors: int = typer.Option(2, help="Number of neighbors to register (default 2: i+1 and i+2)")
):
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_list = load_metadata(metadata_csv)
    # Filter by series and sort by index
    series_meta = [m for m in metadata_list if str(m.series) == str(series)]
    series_meta.sort(key=lambda m: m.index)
    
    if len(series_meta) < 2:
        logging.warning(f"Not enough sections found for series {series}. Found: {len(series_meta)}")
        # If it's a numeric mismatch or something, let's see what we HAVE
        all_series = set(str(m.series) for m in metadata_list)
        logging.info(f"Available series: {all_series}")
        return

    for i in range(len(series_meta)):
        fixed_meta = series_meta[i]
        fixed_path = processed_dir / f"{fixed_meta.section_id}.zarr"
        
        for j in range(1, neighbors + 1):
            if i + j >= len(series_meta):
                break
                
            moving_meta = series_meta[i + j]
            moving_path = processed_dir / f"{moving_meta.section_id}.zarr"
            
            logging.info(f"Registering {moving_meta.section_id} to {fixed_meta.section_id}")
            
            result = register_pair_full(
                fixed_path=fixed_path,
                moving_path=moving_path,
                output_dir=output_dir / moving_meta.section_id,
                pyramid_level=level,
                fixed_id=fixed_meta.section_id,
                moving_id=moving_meta.section_id
            )
            logging.info(f"Result for {moving_meta.section_id} vs {fixed_meta.section_id}: {result['status']}")

if __name__ == "__main__":
    app()
