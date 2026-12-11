import cv2
import numpy as np
from probe_atlas.mask import create_mask, mask_stats


def pale_image():
    rng = np.random.default_rng(0)
    img = np.full((512, 512), 240, dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (400, 400), 232, -1)
    return np.clip(img.astype(int) + rng.integers(0, 6, img.shape), 0, 255).astype(np.uint8)


def test_pale_tissue():
    m = create_mask(pale_image()) > 0
    inside = np.zeros((512, 512), bool); inside[100:401, 100:401] = True
    assert m[250, 250] and not m[20, 20] and (m & inside).sum() / inside.sum() > 0.85


def test_bright_streak():
    img = np.full((512, 512), 200, dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (400, 400), 100, -1)
    streak = np.zeros((512, 512), np.uint8); cv2.line(streak, (0, 0), (511, 511), 255, 10)
    cv2.line(img, (0, 0), (511, 511), 255, 10)
    m = create_mask(img) > 0
    inside = np.zeros((512, 512), bool); inside[100:401, 100:401] = True
    assert m[(streak > 0) & ~inside].mean() < 0.05 and m[200, 350] and m[350, 200]


def test_uint16_matches_uint8():
    a = create_mask(pale_image()) > 0
    b = create_mask(pale_image().astype(np.uint16) * 257) > 0
    assert (a == b).mean() > 0.99


def test_mask_stats_tissue_fraction():
    img = pale_image()
    s = mask_stats(img, create_mask(img))
    assert 0.30 < s["tissue_fraction"] < 0.40


def photomerge_like():
    """White canvas (255), three slightly darker 'tile' rectangles (bg ~245), and a dark tissue blob."""
    rng = np.random.default_rng(1)
    img = np.full((600, 800), 255.0)
    for (x0, y0, x1, y1, v) in [(50, 50, 450, 350, 246), (300, 200, 750, 550, 244), (100, 330, 400, 580, 247)]:
        img[y0:y1, x0:x1] = v
    img += rng.normal(0, 1.0, img.shape) * (img < 254.5)
    cv2.ellipse(img, (380, 300), (90, 40), 20, 0, 360, 90, -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_photomerge_default_treats_tiles_as_tissue():
    m = create_mask(photomerge_like()) > 0
    assert m[100, 100]                       # documents the failure mode when nodata_value is not given


def test_photomerge_with_nodata_follows_tissue():
    img = photomerge_like()
    m = create_mask(img, nodata_value=255) > 0
    truth = np.zeros(img.shape, np.uint8)
    cv2.ellipse(truth, (380, 300), (90, 40), 20, 0, 360, 1, -1)
    truth = truth.astype(bool)
    assert m[300, 380] and not m[100, 100] and not m[500, 600] and not m[570, 20]
    assert (m & truth).sum() / (m | truth).sum() > 0.8


def test_mask_stats_with_nodata_gives_tile_background():
    img = photomerge_like()
    s = mask_stats(img, create_mask(img, nodata_value=255), nodata_value=255)
    assert 243 < s["bg_level"] < 248
