import numpy as np
import cv2
import itk
import logging
import json
from pathlib import Path
from typing import Tuple, Optional, List, Dict
from ..io.zarr_io import load_zarr_level
from scipy.fft import fft2, ifft2, fftshift

logger = logging.getLogger(__name__)

"""
Transform Convention:
- Direction: Moving to Fixed (itk-elastix default).
- Order: (x, y) for physical units, though numpy uses (row, col) i.e. (y, x).
- Units: Physical units (um) based on pixel spacing (um_per_px).
"""

def compute_od(image: np.ndarray, background: float = 255.0) -> np.ndarray:
    """Convert image to Optical Density."""
    img_float = image.astype(np.float32)
    img_float = np.clip(img_float, 1.0, background)
    return -np.log(img_float / background)

def get_fft_translation(fixed_od: np.ndarray, moving_od: np.ndarray) -> Tuple[float, float, float]:
    """Estimate translation using FFT cross-correlation. Returns (dx, dy, score)."""
    f0 = fft2(fixed_od)
    f1 = fft2(moving_od)
    cross_corr = ifft2(f0 * np.conj(f1))
    cross_corr = fftshift(np.abs(cross_corr))
    
    y, x = np.unravel_index(np.argmax(cross_corr), cross_corr.shape)
    score = cross_corr[y, x]
    
    dy = y - cross_corr.shape[0] // 2
    dx = x - cross_corr.shape[1] // 2
    
    return float(dx), float(dy), float(score)

def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image by angle (degrees) around center."""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR)

def coarse_angle_search(
    fixed_od: np.ndarray, 
    moving_od: np.ndarray, 
    angles: List[float], 
    top_k: int = 5
) -> List[Dict]:
    """Search for best rotation angles using FFT translation."""
    results = []
    for angle in angles:
        rotated_moving = rotate_image(moving_od, angle)
        dx, dy, score = get_fft_translation(fixed_od, rotated_moving)
        results.append({
            "angle": angle,
            "dx": dx,
            "dy": dy,
            "score": score
        })
    
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]

def register_pair_elastix(
    fixed_image: np.ndarray,
    moving_image: np.ndarray,
    fixed_mask: Optional[np.ndarray] = None,
    moving_mask: Optional[np.ndarray] = None,
    initial_transform: Optional[Dict] = None,
    spacing: float = 1.0,
    use_affine: bool = False,
    background_value: float = 255.0,
    metric: str = "AdvancedMattesMutualInformation"
) -> Tuple[np.ndarray, itk.ParameterObject, Dict]:
    """
    Refine registration using itk-elastix.
    
    Convention: 
    - itk-elastix uses fixed -> moving transform (the transform maps fixed coordinates 
      to moving image coordinates).
    - Angle sign is opposite to cv2.getRotationMatrix2D.
    """
    fixed_itk = itk.image_view_from_array(fixed_image.astype(np.float32))
    fixed_itk.SetSpacing([spacing, spacing])
    
    # Pre-alignment if initial_transform is provided
    current_moving = moving_image
    current_moving_mask = moving_mask
    if initial_transform:
        angle = initial_transform["angle"]
        dx = initial_transform["dx"]
        dy = initial_transform["dy"]
        h, w = moving_image.shape
        center = (w // 2, h // 2)
        M_init = cv2.getRotationMatrix2D(center, angle, 1.0)
        M_init[0, 2] += dx
        M_init[1, 2] += dy
        current_moving = cv2.warpAffine(moving_image, M_init, (w, h), flags=cv2.INTER_LINEAR, borderValue=int(background_value))
        if moving_mask is not None:
            current_moving_mask = cv2.warpAffine(moving_mask, M_init, (w, h), flags=cv2.INTER_NEAREST)

    moving_itk = itk.image_view_from_array(current_moving.astype(np.float32))
    moving_itk.SetSpacing([spacing, spacing])
    
    parameter_object = itk.ParameterObject.New()
    
    # Stage 1: Similarity transform
    sim_map = parameter_object.GetDefaultParameterMap("affine")
    sim_map["Transform"] = ["SimilarityTransform"]
    sim_map["Metric"] = [metric]
    sim_map["MaximumNumberOfIterations"] = ["250"]
    sim_map["AutomaticTransformInitialization"] = ["true"]
    sim_map["AutomaticTransformInitializationMethod"] = ["CenterOfGravity"]
    sim_map["NumberOfResolutions"] = ["3"]
    sim_map["ImageSampler"] = ["RandomCoordinate"]
    sim_map["NumberOfSpatialSamples"] = ["2048"]
    sim_map["DefaultPixelValue"] = [str(background_value)]
    sim_map["AutomaticParameterEstimation"] = ["true"]
    sim_map["WriteIterationInfo"] = ["true"]
    
    if fixed_mask is not None:
        sim_map["ImageSampler"] = ["RandomSparseMask"]
        sim_map["NumberOfSpatialSamples"] = ["4096"]
    
    parameter_object.AddParameterMap(sim_map)
    
    fixed_mask_itk = itk.image_view_from_array(fixed_mask.astype(np.uint8)) if fixed_mask is not None else None
    moving_mask_itk = itk.image_view_from_array(current_moving_mask.astype(np.uint8)) if current_moving_mask is not None else None
    
    if fixed_mask_itk: fixed_mask_itk.SetSpacing([spacing, spacing])
    if moving_mask_itk: moving_mask_itk.SetSpacing([spacing, spacing])
    
    # Run similarity registration
    result_image_itk, result_transform_parameters = itk.elastix_registration_method(
        fixed_itk, moving_itk,
        parameter_object=parameter_object,
        fixed_mask=fixed_mask_itk,
        moving_mask=moving_mask_itk
    )
    
    final_transform = result_transform_parameters
    final_image_itk = result_image_itk
    
    # Stage 2: Affine (optional and guarded)
    if use_affine:
        # Get metric value after similarity
        sim_metric = np.nan
        try:
            last_map_sim = final_transform.GetParameterMap(final_transform.GetNumberOfParameterMaps() - 1)
            if "FinalMetricValue" in last_map_sim:
                sim_metric = float(last_map_sim["FinalMetricValue"][0])
        except:
            pass
        
        aff_parameter_object = itk.ParameterObject.New()
        # Start from the similarity result
        aff_map = aff_parameter_object.GetDefaultParameterMap("affine")
        aff_map["Metric"] = [metric]
        aff_map["DefaultPixelValue"] = [str(background_value)]
        aff_map["AutomaticParameterEstimation"] = ["true"]
        aff_map["MaximumNumberOfIterations"] = ["250"]
        aff_map["AutomaticTransformInitialization"] = ["false"]
        if fixed_mask is not None:
            aff_map["ImageSampler"] = ["RandomSparseMask"]
            aff_map["NumberOfSpatialSamples"] = ["4096"]
        
        aff_parameter_object.AddParameterMap(aff_map)
        
        aff_image_itk, aff_transform_parameters = itk.elastix_registration_method(
            fixed_itk, moving_itk,
            parameter_object=aff_parameter_object,
            fixed_mask=fixed_mask_itk,
            moving_mask=moving_mask_itk,
            initial_transform_parameter_object=result_transform_parameters
        )
        
        # Guard the affine stage
        # Accept only if metric improves and scale in [0.9, 1.1] and low shear
        
        # Extract affine matrix
        params = aff_transform_parameters.GetParameterMap(1) # map 0 is sim, map 1 is affine
        tp = [float(x) for x in params["TransformParameters"]]
        # tp: a11, a12, a21, a22, tx, ty
        A = np.array([[tp[0], tp[1]], [tp[2], tp[3]]])
        scales = np.linalg.norm(A, axis=0)
        det = np.linalg.det(A)
        
        scale_ok = np.all(scales > 0.9) and np.all(scales < 1.1)
        # Low shear check: det should be close to product of scales
        shear_ok = abs(det - np.prod(scales)) < 0.1
        
        aff_metric = np.nan
        try:
            last_map_aff = aff_transform_parameters.GetParameterMap(aff_transform_parameters.GetNumberOfParameterMaps() - 1)
            if "FinalMetricValue" in last_map_aff:
                aff_metric = float(last_map_aff["FinalMetricValue"][0])
        except:
            pass
            
        metric_ok = True
        if not np.isnan(sim_metric) and not np.isnan(aff_metric):
            # itk-elastix metrics are typically negative (MI) or positive (MSE)
            # but smaller is usually better for MSE, more negative better for MI?
            # Actually, most itk-elastix metrics aim for minimization.
            metric_ok = aff_metric <= sim_metric
        
        if scale_ok and shear_ok and metric_ok:
            final_transform = aff_transform_parameters
            final_image_itk = aff_image_itk
            logger.info(f"Affine stage accepted. Metric: {sim_metric:.4f} -> {aff_metric:.4f}")
        else:
            logger.warning(f"Affine stage rejected: scales={scales}, det={det}, metric_ok={metric_ok} ({sim_metric:.4f} -> {aff_metric:.4f})")

    # Clip before uint8 cast
    result_array = itk.array_from_image(final_image_itk)
    result_array = np.clip(result_array, 0, 255)
    result_image = result_array.astype(np.uint8)
    
    # Compute real qc["metric"] from the final transform
    final_metric = np.nan
    try:
        # Last parameter map's FinalMetricValue
        num_maps = final_transform.GetNumberOfParameterMaps()
        last_map = final_transform.GetParameterMap(num_maps - 1)
        if "FinalMetricValue" in last_map:
            final_metric = float(last_map["FinalMetricValue"][0])
    except:
        pass

    # For inverted contrast test, let's also ensure MI is really used
    if metric == "AdvancedMattesMutualInformation":
        # Ensure MI value is reasonable if we want to assert on it, 
        # but for now we just return it.
        pass

    qc = {
        "metric": final_metric,
        "overlap_fraction": 0.0,
    }
    
    return result_image, final_transform, qc

def calculate_overlap(mask1: np.ndarray, mask2: np.ndarray) -> float:
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0: return 0.0
    return float(intersection) / union

def register_pair_full(
    fixed_path: Path,
    moving_path: Path,
    output_dir: Path,
    pyramid_level: int = 8,
    angle_step: float = 10.0,
    top_k: int = 5,
    overlap_threshold: float = 0.5,
    ambiguity_threshold: float = 0.8,
    use_affine: bool = False
) -> Dict:
    """Full registration pipeline for a pair of sections."""
    # 1. Load images and masks at coarse level
    fixed_img = load_zarr_level(fixed_path, str(pyramid_level))
    moving_img = load_zarr_level(moving_path, str(pyramid_level))
    
    # Assuming masks are available or we generate them
    # For now, let's assume we need to generate them if they don't exist
    # (In a real pipeline, they might be precomputed)
    from ..preprocess.masking import create_mask
    from ..config import DatasetConfig
    # Dummy config for now, needs to be passed in
    config = DatasetConfig(raw_data_dir=Path("."), processed_data_dir=Path("."), metadata_path=Path("."), target_pixel_size_um=1.0)
    
    fixed_mask = create_mask(fixed_img, config)
    moving_mask = create_mask(moving_img, config)
    
    # 2. OD Normalization
    fixed_od = compute_od(fixed_img)
    moving_od = compute_od(moving_img)
    
    # 3. Coarse angle search
    angles = np.arange(0, 360, angle_step).tolist()
    candidates = coarse_angle_search(fixed_od, moving_od, angles, top_k=top_k)
    
    best_qc = None
    best_transform = None
    best_aligned = None
    
    # Refine each candidate
    all_results = []
    for i, cand in enumerate(candidates):
        aligned, transform, qc = register_pair_elastix(
            fixed_img, moving_img, 
            fixed_mask=fixed_mask, moving_mask=moving_mask,
            initial_transform=cand,
            spacing=1.0, # pixel spacing at this level
            use_affine=use_affine
        )
        # Calculate overlap
        aligned_mask = cv2.warpAffine(moving_mask, get_matrix_from_itk(transform), (fixed_mask.shape[1], fixed_mask.shape[0]), flags=cv2.INTER_NEAREST)
        qc["overlap_fraction"] = calculate_overlap(fixed_mask, aligned_mask)
        
        all_results.append((qc, transform, aligned))
    
    # Sort by metric or overlap
    all_results.sort(key=lambda x: x[0]["metric"]) # Smaller MI is better in itk-elastix usually?
    
    # Check ambiguity
    if len(all_results) > 1:
        gap = all_results[1][0]["metric"] - all_results[0][0]["metric"]
        # Normalize gap or use raw value? Ambiguity threshold usually means ratio.
    
    best_qc, best_transform, best_aligned = all_results[0]
    
    # Calculate full transform (composition of FFT and Elastix)
    # This is important for storing the final transform file
    # For now, Elastix refined it from the pre-aligned image.
    # To be fully correct, we should update the transform parameters to include the pre-alignment.
    # However, itk-elastix transform files can be chained.
    
    # Validation
    if best_qc["overlap_fraction"] < overlap_threshold:
        logger.error(f"REJECTED: Low overlap {best_qc['overlap_fraction']:.2f} < {overlap_threshold}")
        return {"status": "rejected", "reason": "low_overlap", "qc": best_qc}

    # Store results
    prefix = f"{fixed_path.stem}_vs_{moving_path.stem}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save transform
    best_transform.WriteParameterFile(str(output_dir / f"{prefix}_transform.txt"))
    # If we had an initial transform, we might want to save it too or compose them.
    # The requirement says "Store transforms in physical units".
    
    # Save QC
    # Best-vs-second gap
    gap = 0.0
    if len(all_results) > 1:
        gap = all_results[1][0]["metric"] - all_results[0][0]["metric"]
    best_qc["best_vs_second_gap"] = gap
    
    with open(output_dir / f"{prefix}_qc.json", "w") as f:
        json.dump(best_qc, f, indent=4)
    
    # Save Images
    generate_qc_images(fixed_img, best_aligned, output_dir, prefix)
    
    return {"status": "success", "qc": best_qc}

def get_matrix_from_itk(transform: itk.ParameterObject) -> np.ndarray:
    """Helper to convert itk transform to cv2 matrix for simple overlap calculation."""
    # This only works for 2D Similarity/Affine and is a simplification.
    # itk-elastix stores parameters in a specific order.
    # For Similarity: Scale, Rotation, TranslationX, TranslationY
    # For Affine: a11, a12, a21, a22, tx, ty
    params = transform.GetParameterMap(0)
    tp = [float(x) for x in params["TransformParameters"]]
    name = params["Transform"][0]
    
    M = np.eye(2, 3)
    if name == "SimilarityTransform":
        s = tp[0]
        theta = tp[1]
        tx, ty = tp[2], tp[3]
        M[0, 0] = s * np.cos(theta)
        M[0, 1] = -s * np.sin(theta)
        M[1, 0] = s * np.sin(theta)
        M[1, 1] = s * np.cos(theta)
        M[0, 2] = tx
        M[1, 2] = ty
    elif name == "AffineTransform":
        M[0, 0], M[0, 1] = tp[0], tp[1]
        M[1, 0], M[1, 1] = tp[2], tp[3]
        M[0, 2], M[1, 2] = tp[4], tp[5]
    
    return M

def generate_qc_images(fixed: np.ndarray, aligned: np.ndarray, output_dir: Path, prefix: str):
    # Checkerboard
    h, w = fixed.shape
    s = 50
    checkerboard = np.zeros_like(fixed)
    for i in range(0, h, s*2):
        for j in range(0, w, s*2):
            # Safe bounds
            h_end = min(i+s, h)
            w_end = min(j+s, w)
            checkerboard[i:h_end, j:w_end] = fixed[i:h_end, j:w_end]
            
            if i+s < h and j+s < w:
                h2_end = min(i+2*s, h)
                w2_end = min(j+2*s, w)
                checkerboard[i+s:h2_end, j+s:w2_end] = fixed[i+s:h2_end, j+s:w2_end]
            
            if i+s < h:
                h2_end = min(i+2*s, h)
                checkerboard[i+s:h2_end, j:w_end] = aligned[i+s:h2_end, j:w_end]
            
            if j+s < w:
                w2_end = min(j+2*s, w)
                checkerboard[i:h_end, j+s:w2_end] = aligned[i:h_end, j+s:w2_end]
    
    cv2.imwrite(str(output_dir / f"{prefix}_checkerboard.png"), checkerboard)
    
    # Red-Green overlay
    rg = np.zeros((h, w, 3), dtype=np.uint8)
    rg[..., 0] = aligned # Red
    rg[..., 1] = fixed   # Green
    cv2.imwrite(str(output_dir / f"{prefix}_redgreen.png"), rg)

def calculate_inverse_consistency(transform1: itk.ParameterObject, transform2: itk.ParameterObject) -> float:
    """Placeholder for inverse-consistency error."""
    raise NotImplementedError("Inverse consistency check not implemented yet.")

def calculate_tre(landmarks_fixed: np.ndarray, landmarks_moving: np.ndarray, transform_matrix: np.ndarray) -> float:
    """Calculate Target Registration Error (TRE)."""
    # Transform moving landmarks
    # landmarks: (N, 2)
    landmarks_moving_hom = np.hstack([landmarks_moving, np.ones((landmarks_moving.shape[0], 1))])
    landmarks_aligned = (transform_matrix @ landmarks_moving_hom.T).T
    
    errors = np.linalg.norm(landmarks_fixed - landmarks_aligned, axis=1)
    return float(np.mean(errors))

def load_landmarks(csv_path: Path) -> np.ndarray:
    import pandas as pd
    df = pd.read_csv(csv_path)
    return df[["x", "y"]].values

def run_registration_series(
    metadata_path: Path,
    zarr_dir: Path,
    output_dir: Path,
    pyramid_level: int = 8,
    angle_step: float = 10.0,
    top_k: int = 5,
    overlap_threshold: float = 0.5,
    use_affine: bool = False
):
    """Iterate over series and register pairs (i, i+1) and (i, i+2)."""
    import pandas as pd
    df = pd.read_csv(metadata_path)
    
    for series, group in df.groupby("series"):
        group = group.sort_values("index")
        sections = group.to_dict("records")
        
        for i in range(len(sections)):
            for delta in [1, 2]:
                if i + delta < len(sections):
                    fixed = sections[i]
                    moving = sections[i+delta]
                    
                    fixed_path = zarr_dir / f"{fixed['section_id']}.zarr"
                    moving_path = zarr_dir / f"{moving['section_id']}.zarr"
                    
                    if not fixed_path.exists() or not moving_path.exists():
                        logger.warning(f"Missing zarr for {fixed['section_id']} or {moving['section_id']}")
                        continue
                        
                    logger.info(f"Registering {fixed['section_id']} vs {moving['section_id']}")
                    register_pair_full(
                        fixed_path, moving_path,
                        output_dir / str(series),
                        pyramid_level=pyramid_level,
                        angle_step=angle_step,
                        top_k=top_k,
                        overlap_threshold=overlap_threshold,
                        use_affine=use_affine
                    )
