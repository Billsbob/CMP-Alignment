import numpy as np
from scipy.ndimage import zoom
import logging

logger = logging.getLogger(__name__)

def rescale_to_pixel_size(image: np.ndarray, current_size: float, target_size: float) -> np.ndarray:
    scale_factor = current_size / target_size
    if not np.isclose(scale_factor, 1.0, atol=1e-3):
        logger.info(f"Rescaling image by {scale_factor:.4f}")
        return zoom(image, scale_factor, order=1)
    return image
