import numpy as np
import cv2
import logging
from ..config import DatasetConfig

logger = logging.getLogger(__name__)

def create_mask(image: np.ndarray, config: DatasetConfig) -> np.ndarray:
    """
    Threshold + morphology on background to create tissue mask.
    Assumes dark signal on light background (8-bit grayscale).
    """
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    
    if config.mask_threshold <= 0:
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(blur, config.mask_threshold, 255, cv2.THRESH_BINARY_INV)
    
    # Morphology to clean up
    ksize = config.morphology_kernel_size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    return mask
