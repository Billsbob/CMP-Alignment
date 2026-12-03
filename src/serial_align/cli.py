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
from .baseline.elastix import register_pair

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
    pixel_size: float = typer.Option(0.1, help="Target pixel size in um")
):
    config = DatasetConfig(
        raw_data_dir=raw_dir,
        processed_data_dir=output_dir,
        metadata_path=metadata_csv,
        target_pixel_size_um=pixel_size
    )
    metadata_list = load_metadata(metadata_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for meta in metadata_list:
        # Try to find the file in raw_dir
        input_path = raw_dir / meta.filename
        if not input_path.exists():
            # Try adding .tif if it's missing in metadata
            if not meta.filename.lower().endswith(".tif"):
                input_path = raw_dir / (meta.filename + ".tif")
            
            if not input_path.exists():
                # Case sensitivity check for extension
                input_path = raw_dir / (meta.filename + ".TIF")

        if not input_path.exists():
            logging.warning(f"File {meta.filename} not found in {raw_dir}. Skipping.")
            continue
        
        output_zarr_path = output_dir / f"{Path(input_path.name).stem}.zarr"
        
        logging.info(f"Ingesting {input_path.name}...")
        image = read_tiff(input_path)
        image = rescale_to_pixel_size(image, meta.pixel_size_um, config.target_pixel_size_um)
        write_zarr_pyramid(image, output_zarr_path, config.pyramid_levels)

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
    mask_dir: Path = typer.Option(..., help="Directory with masks"),
    output_dir: Path = typer.Option(..., help="Directory for aligned images"),
    series: str = typer.Option(..., help="Series ID to register (e.g. 5738_24)"),
    level: str = typer.Option("4", help="Pyramid level to use for registration")
):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    zarr_files = list(processed_dir.glob(f"{series}_*.zarr"))
    zarr_files.sort(key=lambda p: parse_filename(p.name.replace(".zarr", ".tif"))["section_index"])
    
    if len(zarr_files) < 2:
        logging.warning(f"Not enough sections found for series {series}")
        return

    # First section
    fixed_path = zarr_files[0]
    fixed_image = load_zarr_level(fixed_path, level)
    cv2.imwrite(str(output_dir / f"{fixed_path.stem}_aligned.png"), np.clip(fixed_image, 0, 255).astype(np.uint8))
    
    for i in range(1, len(zarr_files)):
        moving_path = zarr_files[i]
        logging.info(f"Registering {moving_path.name} to {fixed_path.name}")
        moving_image = load_zarr_level(moving_path, level)
        
        aligned_image, _ = register_pair(fixed_image, moving_image)
        output_image = np.clip(aligned_image, 0, 255).astype(np.uint8)
        cv2.imwrite(str(output_dir / f"{moving_path.stem}_aligned.png"), output_image)
        
        fixed_image = aligned_image
        fixed_path = moving_path

if __name__ == "__main__":
    app()
