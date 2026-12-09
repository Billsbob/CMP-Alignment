import pytest
import cv2
import numpy as np
from probe_atlas.mask import create_mask
from probe_atlas.walls import find_wall_candidates


def test_find_wall_candidates_1():
    # 1. Base image: 400x600, 240 gray. Rectangle (150,120)-(560,300) at 200.
    # Add circle at (0,0), radius 90, value 60.
    # Expect flagged[10,10] == 255, flagged[200,300] == 0, exactly one entry in info with flagged True.
    img = np.full((400, 600), 240, dtype=np.uint8)
    # cv2.rectangle(img, pt1, pt2, color, thickness) -> pt1/pt2 are (x,y)
    cv2.rectangle(img, (150, 120), (560, 300), 200, -1)
    cv2.circle(img, (0, 0), 90, 60, -1)

    img_f32 = img.astype(np.float32)
    mask = create_mask(img_f32)
    flagged, info = find_wall_candidates(img_f32, mask)

    assert flagged[10, 10] == 255
    assert flagged[300, 200] == 0  # wait, flagged[200, 300] is row 200, col 300
    assert flagged[200, 300] == 0
    assert sum(1 for p in info if p["flagged"]) == 1


def test_find_wall_candidates_2():
    # 2. Add cv2.circle at (60,200), radius 40, value 60 (does not touch the border): flagged.sum() == 0.
    img = np.full((400, 600), 240, dtype=np.uint8)
    cv2.rectangle(img, (150, 120), (560, 300), 200, -1)
    cv2.circle(img, (60, 200), 40, 60, -1)

    img_f32 = img.astype(np.float32)
    mask = create_mask(img_f32)
    flagged, info = find_wall_candidates(img_f32, mask)

    assert flagged.sum() == 0


def test_find_wall_candidates_3():
    # 3. Image 400x600 of 240 with rectangle (0,100)-(300,300) at 60 (one dark piece touching the border):
    # flagged.sum() == 0.
    img = np.full((400, 600), 240, dtype=np.uint8)
    cv2.rectangle(img, (0, 100), (300, 300), 60, -1)

    img_f32 = img.astype(np.float32)
    mask = create_mask(img_f32)
    flagged, info = find_wall_candidates(img_f32, mask)

    assert flagged.sum() == 0


def test_find_wall_candidates_4():
    # 4. Rectangle (150,120)-(560,300) at value 100, plus cv2.circle at (0,0) radius 90 at value 200
    # (brighter border piece): flagged.sum() == 0.
    img = np.full((400, 600), 240, dtype=np.uint8)
    cv2.rectangle(img, (150, 120), (560, 300), 100, -1)
    cv2.circle(img, (0, 0), 90, 200, -1)

    img_f32 = img.astype(np.float32)
    mask = create_mask(img_f32)
    flagged, info = find_wall_candidates(img_f32, mask)

    assert flagged.sum() == 0


def test_find_wall_candidates_5():
    # 5. Empty mask (all zeros) on a 50x50 image: flagged.sum() == 0 and info == [].
    img = np.full((50, 50), 240, dtype=np.float32)
    mask = np.zeros((50, 50), dtype=np.uint8)
    flagged, info = find_wall_candidates(img, mask)

    assert flagged.sum() == 0
    assert info == []


def test_find_wall_candidates_6():
    # 6. Shapes (5,5) and (6,6) raise ValueError.
    img = np.zeros((5, 5), dtype=np.float32)
    mask = np.zeros((6, 6), dtype=np.uint8)
    with pytest.raises(ValueError, match="image and mask must have the same shape"):
        find_wall_candidates(img, mask)
