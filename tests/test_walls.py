import cv2
import numpy as np
import pytest
from probe_atlas.walls import find_walls


def scene(h, w, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 240.0, np.float32) + rng.normal(0, 1.0, (h, w)).astype(np.float32)
    return img, rng


def add_wall(img, rng, r):
    wall = np.zeros(img.shape, np.float32)
    cv2.circle(wall, (0, 0), r, 1.0, -1)
    wall = cv2.GaussianBlur(wall, (0, 0), r / 12)
    img[:] = img * (1 - wall) + 60 * wall + rng.normal(0, 1.5, img.shape).astype(np.float32) * wall


def add_rough_tissue(img, rng, x0, y0, x1, y1, mean=90):
    img[y0:y1, x0:x1] = mean + rng.normal(0, 25, (y1 - y0, x1 - x0)).astype(np.float32)


def test_clean_image_no_wall():
    img, rng = scene(400, 600)
    add_rough_tissue(img, rng, 200, 150, 500, 300)
    assert find_walls(img, 240.0).sum() == 0


def test_corner_wall_found():
    img, rng = scene(400, 600)
    add_wall(img, rng, 130)
    wm = find_walls(img, 240.0)
    assert wm[10, 10] == 255 and wm[200, 300] == 0


def test_dark_rough_tissue_touching_border_is_not_a_wall():
    img, rng = scene(400, 600)
    add_rough_tissue(img, rng, 0, 150, 600, 300)
    assert find_walls(img, 240.0).sum() == 0


def test_tissue_next_to_a_wall_is_kept():
    img, rng = scene(400, 600)
    add_wall(img, rng, 130)
    add_rough_tissue(img, rng, 120, 150, 500, 300)
    wm = find_walls(img, 240.0)
    assert wm[10, 10] == 255 and (wm[180:270, 250:450] > 0).mean() < 0.02


def test_large_image_uses_downsized_analysis():
    img, rng = scene(1600, 2400)
    add_wall(img, rng, 520)
    add_rough_tissue(img, rng, 800, 600, 2000, 1200)
    wm = find_walls(img, 240.0)
    assert wm.shape == img.shape and wm[20, 20] == 255 and (wm[700:1100, 1000:1900] > 0).mean() < 0.02


def test_three_d_input_raises():
    with pytest.raises(ValueError):
        find_walls(np.zeros((4, 4, 3), np.float32), 240.0)


def test_nonpositive_background_raises():
    with pytest.raises(ValueError):
        find_walls(np.zeros((10, 10), np.float32), 0.0)
