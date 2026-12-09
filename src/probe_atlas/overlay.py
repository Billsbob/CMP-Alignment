import numpy as np
import cv2
from pathlib import Path

def save_overlay(image: np.ndarray, mask: np.ndarray, path: Path, max_side: int = 1200, flagged: np.ndarray = None) -> None:
    if image.shape != mask.shape:
        raise ValueError("Image and mask must have the same shape.")
    if flagged is not None and image.shape != flagged.shape:
        raise ValueError("flagged must have the same shape as image.")
    if image.dtype != np.float32:
        raise ValueError("Image must be float32.")
    if mask.dtype != np.uint8:
        raise ValueError("Mask must be uint8.")
    
    # Check if mask values are only 0 and 255
    if not np.all(np.isin(mask, [0, 255])):
        # Although the prompt says "mask: uint8 0/255, same shape; otherwise raise ValueError", 
        # it might mean it should be exactly those values.
        # Let's be strict as per "otherwise raise ValueError".
        raise ValueError("Mask must contain only 0 and 255.")

    h, w = image.shape
    
    # Convert image to uint8
    img_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2BGR)
    
    # Find outlines
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw them in red (0,0,255) with thickness = max(2, int(max(h, w) / 400))
    thickness = max(2, int(max(h, w) / 400))
    cv2.drawContours(img_bgr, contours, -1, (0, 0, 255), thickness)

    if flagged is not None:
        f_contours, _ = cv2.findContours(flagged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img_bgr, f_contours, -1, (0, 255, 255), thickness)
    
    # Downscale so the longest side equals max_side using cv2.INTER_AREA. Never upscale.
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Create parent folders, then write the PNG
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded_img = cv2.imencode(".png", img_bgr)
    if success:
        encoded_img.tofile(str(path))
    else:
        raise RuntimeError("Failed to encode image to PNG.")
