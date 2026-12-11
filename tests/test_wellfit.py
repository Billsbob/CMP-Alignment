import cv2
import numpy as np
import pytest
from probe_atlas.wellfit import fit_well_circle


def outside_disk(h, w, cx, cy, r):
    yy, xx = np.mgrid[:h, :w]
    return (((xx - cx) ** 2 + (yy - cy) ** 2) > r ** 2).astype(np.uint8) * 255


def test_recovers_center_and_radius():
    f = fit_well_circle(outside_disk(800, 1200, 600, 400, 500))
    assert f["ok"] and abs(f["cx"] - 600) < 6 and abs(f["cy"] - 400) < 6 and abs(f["r"] - 500) < 6


def test_bumpy_edge_still_within_2_percent():
    wall = outside_disk(800, 1200, 600, 400, 500).astype(np.float32)
    rng = np.random.default_rng(0)
    wall = cv2.GaussianBlur(wall, (0, 0), 3) + rng.normal(0, 40, wall.shape).astype(np.float32)
    wall = (cv2.GaussianBlur(wall, (0, 0), 2) > 127).astype(np.uint8) * 255
    f = fit_well_circle(wall)
    assert f["ok"] and abs(f["r"] - 500) < 10


def test_short_arc_is_rejected():
    wall = outside_disk(800, 1200, 600, 400, 640)
    wall[:, 100:] = 0
    wall[300:, :] = 0
    f = fit_well_circle(wall)
    assert not f["ok"] and "arc too short" in f["reason"]


def test_no_wall():
    f = fit_well_circle(np.zeros((300, 300), np.uint8))
    assert not f["ok"] and f["reason"] == "too few edge points"


def test_large_image_returns_input_pixel_units():
    f = fit_well_circle(outside_disk(2400, 3600, 1800, 1200, 1500))
    assert f["ok"] and abs(f["r"] - 1500) < 25 and abs(f["cx"] - 1800) < 25


def test_straight_edge_is_not_trusted():
    wall = np.zeros((800, 1200), np.uint8)
    wall[:, 1000:] = 255
    f = fit_well_circle(wall)
    assert (not f["ok"]) or f["r"] > 5000


def test_three_d_input_raises():
    with pytest.raises(ValueError):
        fit_well_circle(np.zeros((4, 4, 3), np.uint8))