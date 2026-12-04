"""End-to-end smoke tests: scan -> ingest -> mask -> register-baseline on synthetic sections.

Conventions pinned here (change deliberately, never to make a test pass):
  * Section i is the base image warped by M_i (2x3, cv2 convention: src point p -> dst point M_i p).
    So a tissue feature at base point p appears at M_i p in section i.
  * For a pair (fixed = section i, moving = section j), the true MOVING -> FIXED point map is
        E = M_i @ inv(M_j)      (3x3 homogeneous)
  * COMPOSED_MAPS says which direction <prefix>_composed_matrix.txt is documented to store.
Matrices are compared by where they send landmark points, not by raw entries, so the
center of rotation and parameterisation cannot cause false failures.
"""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import tifffile

SIZE = 512
CENTER = (SIZE / 2.0, SIZE / 2.0)
COMPOSED_MAPS = "moving_to_fixed"      # or "fixed_to_moving"
POINT_TOL_PX = 1.5                     # max landmark error accepted (pixels at level 1)
OVERLAP_MIN = 0.6

# Landmarks in BASE-image coordinates (asymmetric on purpose, so rotations are unambiguous)
LANDMARKS = np.array([[100, 160], [400, 260], [200, 380],
                      [380, 140], [150, 400], [230, 450]], dtype=float)


# ----------------------------------------------------------------------------- helpers
def to3(M):
    M = np.asarray(M, dtype=float)
    return np.vstack([M, [0.0, 0.0, 1.0]]) if M.shape == (2, 3) else M


def apply(M3, pts):
    h = np.hstack([pts, np.ones((len(pts), 1))])
    return (to3(M3) @ h.T).T[:, :2]


def base_image():
    """Scalene triangle + circle + small rectangle: no rotational symmetry at all.
    (A square is 4-fold symmetric and a rectangle 2-fold, which let wrong 90/180 deg results look fine.)"""
    img = np.full((SIZE, SIZE), 240, dtype=np.uint8)
    cv2.fillPoly(img, [np.array([[100, 160], [400, 260], [200, 380]], dtype=np.int32)], 50)
    cv2.circle(img, (380, 140), 40, 90, -1)
    cv2.rectangle(img, (150, 400), (230, 450), 120, -1)
    return img


def make_M(i, step_deg, step_tx, step_ty):
    M = cv2.getRotationMatrix2D(CENTER, i * step_deg, 1.0)
    M[0, 2] += i * step_tx
    M[1, 2] += i * step_ty
    return M


def create_synthetic_data(raw_dir, filenames, step_deg=0.0, step_tx=5.0, step_ty=-3.0):
    base = base_image()
    transforms = {}
    for i, fname in enumerate(filenames):
        M = make_M(i, step_deg, step_tx, step_ty)
        tifffile.imwrite(raw_dir / fname, cv2.warpAffine(base, M, (SIZE, SIZE), borderValue=240))
        transforms[fname] = M
    return transforms


def load_matrix(path):
    A = np.atleast_2d(np.loadtxt(path))
    if A.shape not in [(2, 3), (3, 3)]:
        raise AssertionError(f"{path.name}: unexpected matrix shape {A.shape}")
    return to3(A)


def landmark_errors(rec3, Mi, Mj, maps):
    """Per-landmark error (px) of a recovered matrix, given the documented direction."""
    in_fixed = apply(to3(Mi), LANDMARKS)       # where each landmark sits in the fixed section
    in_moving = apply(to3(Mj), LANDMARKS)      # ... and in the moving section
    if maps == "moving_to_fixed":
        return np.linalg.norm(apply(rec3, in_moving) - in_fixed, axis=1)
    return np.linalg.norm(apply(rec3, in_fixed) - in_moving, axis=1)


def assert_matrix_recovers(rec3, Mi, Mj, label):
    err = landmark_errors(rec3, Mi, Mj, COMPOSED_MAPS)
    if err.max() < POINT_TOL_PX:
        return
    other = "fixed_to_moving" if COMPOSED_MAPS == "moving_to_fixed" else "moving_to_fixed"
    err_other = landmark_errors(rec3, Mi, Mj, other)
    hint = ("matches the OPPOSITE direction -> convention mismatch between the code and COMPOSED_MAPS"
            if err_other.max() < POINT_TOL_PX else
            "matches neither direction -> the registration result itself is off")
    pytest.fail(f"{label}: max landmark error {err.max():.2f}px (tol {POINT_TOL_PX}); {hint}.\n"
                f"recovered=\n{np.round(rec3, 3)}\nlandmark errors (documented dir)={np.round(err, 2)}\n"
                f"landmark errors (other dir)={np.round(err_other, 2)}")


def run_cli(*args):
    res = subprocess.run(["serial-align", *map(str, args)], capture_output=True, text=True)
    if res.returncode != 0:
        pytest.fail(f"serial-align {' '.join(map(str, args))} failed ({res.returncode}):\n"
                    f"{res.stdout[-1500:]}\n{res.stderr[-1500:]}")
    return res


def run_pipeline(test_dir, raw_dir, series):
    metadata_csv = test_dir / "metadata.csv"
    processed_dir, mask_dir, aligned_dir = test_dir / "processed", test_dir / "masks", test_dir / "aligned"
    run_cli("scan", "--data-dir", raw_dir, "--metadata-csv", metadata_csv)
    df = pd.read_csv(metadata_csv).sort_values("index").reset_index(drop=True)
    run_cli("ingest", "--raw-dir", raw_dir, "--metadata-csv", metadata_csv,
            "--output-dir", processed_dir, "--pixel-size", "0.5")
    run_cli("mask", "--processed-dir", processed_dir, "--output-dir", mask_dir)
    run_cli("register-baseline", "--processed-dir", processed_dir, "--metadata-csv", metadata_csv,
            "--output-dir", aligned_dir, "--series", series, "--level", "1", "--neighbors", "2")
    return df, aligned_dir


def check_all_pairs(df, aligned_dir, M_by_file):
    n = len(df)
    assert n >= 3, f"expected >=3 sections in metadata, got {n}"
    checked = 0
    for i in range(n):
        for j in (1, 2):
            if i + j >= n:
                continue
            fixed_id, moving_id = df.loc[i, "section_id"], df.loc[i + j, "section_id"]
            pair_dir, prefix = aligned_dir / moving_id, f"{fixed_id}_vs_{moving_id}"
            for suffix in ("elastix_transform.txt", "qc.json", "composed_matrix.txt",
                           "redgreen.png", "checkerboard.png"):
                assert (pair_dir / f"{prefix}_{suffix}").exists(), f"missing {prefix}_{suffix}"
            qc = json.loads((pair_dir / f"{prefix}_qc.json").read_text())
            assert np.isfinite(qc["metric"]) and np.isfinite(qc["overlap_fraction"]), f"{prefix}: non-finite QC {qc}"
            assert qc["overlap_fraction"] > OVERLAP_MIN, f"{prefix}: overlap {qc['overlap_fraction']:.2f}"
            rec3 = load_matrix(pair_dir / f"{prefix}_composed_matrix.txt")
            assert_matrix_recovers(rec3, M_by_file[df.loc[i, "file"]], M_by_file[df.loc[i + j, "file"]], prefix)
            checked += 1
    assert checked == (n - 1) + (n - 2), f"expected {(n - 1) + (n - 2)} pairs, checked {checked}"


# ----------------------------------------------------------------------------- tests
@pytest.mark.slow
def test_e2e_smoke(tmp_path):
    """Translation-only sections; pipeline run twice to check idempotence."""
    raw_dir = tmp_path / "raw"; raw_dir.mkdir()
    filenames = ["5738_24_EAK_20x_01_E.tif", "5738_24_EAK_20x_02_TT.tif",
                 "5738_24_EAK_20x_03_E.tif", "5738_24_EAK_20x_04_E.tif"]
    M_by_file = create_synthetic_data(raw_dir, filenames, step_deg=0.0, step_tx=5.0, step_ty=-3.0)
    for _ in range(2):
        df, aligned_dir = run_pipeline(tmp_path, raw_dir, series="5738")
        assert len(df) == len(filenames)
        check_all_pairs(df, aligned_dir, M_by_file)


@pytest.mark.slow
@pytest.mark.rotation
def test_e2e_rotation(tmp_path):
    """Each section rotated 12 deg more than the previous one (about the image center).
    This exercises the coarse angle search. If it fails, report the numbers; do not loosen it."""
    raw_dir = tmp_path / "raw"; raw_dir.mkdir()
    filenames = ["5738_24_EAK_20x_01_E.tif", "5738_24_EAK_20x_02_TT.tif", "5738_24_EAK_20x_03_E.tif"]
    M_by_file = create_synthetic_data(raw_dir, filenames, step_deg=12.0, step_tx=6.0, step_ty=-4.0)
    df, aligned_dir = run_pipeline(tmp_path, raw_dir, series="5738")
    check_all_pairs(df, aligned_dir, M_by_file)


@pytest.mark.slow
def test_e2e_negative_pair_rejected(tmp_path):
    """Unrelated content must be rejected with a logged reason."""
    neg_dir = tmp_path / "negative"; neg_dir.mkdir()
    rng = np.random.default_rng(0)
    tifffile.imwrite(neg_dir / "fixed.tif", np.full((SIZE, SIZE), 240, dtype=np.uint8))
    tifffile.imwrite(neg_dir / "moving.tif", rng.integers(0, 255, (SIZE, SIZE), dtype=np.uint8))
    neg_metadata = tmp_path / "neg_metadata.csv"
    pd.DataFrame([
        {"section_id": "f", "file": "fixed.tif", "series": "neg", "slide": 1, "well": 1, "index": 1, "probe": "E", "um_per_px": 0.5},
        {"section_id": "m", "file": "moving.tif", "series": "neg", "slide": 1, "well": 2, "index": 2, "probe": "TT", "um_per_px": 0.5},
    ]).to_csv(neg_metadata, index=False)

    run_cli("ingest", "--raw-dir", neg_dir, "--metadata-csv", neg_metadata,
            "--output-dir", tmp_path / "neg_proc", "--pixel-size", "0.5")
    res = run_cli("register-baseline", "--processed-dir", tmp_path / "neg_proc", "--metadata-csv", neg_metadata,
                  "--output-dir", tmp_path / "neg_aligned", "--series", "neg", "--level", "1")
    out = (res.stdout + res.stderr).lower()
    assert "rejected" in out and "low_overlap" in out, f"expected rejection with reason, got:\n{out[-1500:]}"