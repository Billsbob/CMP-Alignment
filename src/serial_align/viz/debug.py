import cv2
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def save_mask_debug(image: np.ndarray, mask: np.ndarray, output_path: Path):
    """
    Saves a side-by-side visualization of image and its mask.
    """
    # Resize mask to match image if necessary
    if mask.shape != image.shape:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    
    # Create an overlay (red for mask)
    color_mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    color_mask[mask > 0] = [0, 0, 255] # Red tissue
    
    combined = np.hstack([cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), color_mask])
    cv2.imwrite(str(output_path), combined)
    logger.info(f"Saved mask debug visualization to {output_path}")
