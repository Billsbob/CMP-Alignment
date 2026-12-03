# serial-align

Auto-alignment of serial sections stained with different probes. This skeleton covers
stage 1 (ingest) and stage 2 (tissue masking). Later stages (baseline registration,
embedding, deformable refinement, global solve, validation, profiling) are intentionally absent.

## Quick start
    pip install -e ".[dev]"
    # put TIFFs in data/raw/ and fill in configs/metadata.csv (um_per_px from acquisition metadata!)
    serial-align --config configs/default.toml run --all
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
- Every stage writes artifacts to outputs/<stage>/<section_id>/ and returns that path.
- Image arrays are (row, col) = (y, x). Document the transform convention (fixed->moving or
  moving->fixed) in the registration module before writing any registration code.
