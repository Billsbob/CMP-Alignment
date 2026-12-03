import pytest
from pathlib import Path
import numpy as np
import zarr
import cv2
import itk
from serial_align.baseline.elastix import register_pair

def test_register_pair_trivial():
    # Create two identical images with 0 background
    img = np.zeros((256, 256), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (150, 150), 200, -1)
    cv2.circle(img, (180, 180), 40, 150, -1) # Add more features
    
    # Moving image is slightly shifted and rotated
    rows, cols = img.shape
    # Small perturbations
    M = cv2.getRotationMatrix2D((cols/2, rows/2), 3, 1.0)
    M[0, 2] += 5
    M[1, 2] -= 3
    moving_img = cv2.warpAffine(img, M, (cols, rows), borderValue=0)
    
    aligned, transform = register_pair(img, moving_img)
    
    assert aligned.shape == img.shape
    # Check if similarity increased (hard to check exact values without ground truth, 
    # but aligned should be closer to img than moving_img was)
    
    mse_before = np.mean((img.astype(float) - moving_img.astype(float))**2)
    mse_after = np.mean((img.astype(float) - aligned.astype(float))**2)
    
    assert mse_after < mse_before
