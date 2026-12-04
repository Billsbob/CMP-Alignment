# serial-align

Auto-alignment of serial sections stained with different probes. This skeleton covers
stage 1 (ingest) and stage 2 (tissue masking). Later stages (baseline registration,
embedding, deformable refinement, global solve, validation, profiling) are intentionally absent.

## Quick start
    pip install -e .
    # put TIFFs in data/raw/
    serial-align scan --data-dir data/raw/ --metadata-csv configs/metadata.csv
    serial-align ingest --raw-dir data/raw/ --metadata-csv configs/metadata.csv --output-dir data/processed/
    serial-align mask --processed-dir data/processed/ --output-dir data/masks/
    serial-align register-baseline --processed-dir data/processed/ --metadata-csv configs/metadata.csv --output-dir data/aligned/ --series 5738
    pytest

## Layout
    src/serial_align/
      config.py        typed config (configs/default.toml)
      io/              TIFF + metadata CSV + npy helpers
      preprocess/      pyramid.py (rescale, pyramid), mask.py (tissue mask)
      viz/             debug overlays
      stages.py        run_ingest, run_masking (explicit inputs/outputs, artifacts on disk)
      cli.py           one subcommand per stage

## Conventions
- Pixel size comes from metadata.csv, never from TIFF dpi tags.
- Every stage writes artifacts to processed/ or aligned/ and returns that path.
- Image arrays are (row, col) = (y, x). Document the transform convention (moving->fixed) 
  in the registration module.
