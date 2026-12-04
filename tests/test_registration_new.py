import pytest
import numpy as np
import cv2
import itk
import zarr
import json
from pathlib import Path
from serial_align.baseline.registration import (
    register_pair_elastix, coarse_angle_search, compute_od, 
    get_matrix_from_itk, calculate_tre
)

def transform_points(points, parameter_object, img_for_spacing):
    import tempfile
    from pathlib import Path
    import os
    with tempfile.TemporaryDirectory() as tmp_dir:
        pts_file = Path(tmp_dir) / "pts.txt"
        with open(pts_file, "w") as f:
            f.write("point\n")
            f.write(f"{len(points)}\n")
            for p in points:
                f.write(f"{p[0]} {p[1]}\n")
        
        # Use itk-elastix transformix
        itk_img = itk.image_view_from_array(img_for_spacing.astype(np.float32))
        itk_img.SetSpacing([1.0, 1.0])
        transformed_itk = itk.transformix_filter(
            itk_img, 
            transform_parameter_object=parameter_object, 
            fixed_point_set_file_name=str(pts_file),
            output_directory=tmp_dir
        )
        
        # The output file is outputpoints.txt in output_directory
        out_pts_file = Path(tmp_dir) / "outputpoints.txt"
        transformed_points = []
        with open(out_pts_file, "r") as f:
            for line in f:
                if "OutputPoint =" in line:
                    # Format: ... OutputPoint = [ 150.000000 150.000000 ] ...
                    parts = line.split("OutputPoint = [")[1].split("]")[0].split()
                    transformed_points.append([float(parts[0]), float(parts[1])])
        return np.array(transformed_points)

def create_synthetic_pair(tmp_path):
    np.random.seed(42) # For reproducibility
    # Create fixed image
    img = np.full((512, 512), 255, dtype=np.uint8)
    cv2.rectangle(img, (150, 150), (350, 350), 50, -1)
    cv2.circle(img, (400, 400), 50, 100, -1)
    
    # Simple translation and rotation around center to match default registration
    h, w = 512, 512
    center = (w // 2, h // 2)
    angle = 5.0
    tx = 10.0
    ty = 10.0
    scale = 1.0 
    
    M = cv2.getRotationMatrix2D(center, angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    
    moving = cv2.warpAffine(img, M, (512, 512), borderValue=255)
    
    # Landmarks
    # fixed -> moving: M
    # fixed: l_fixed
    # moving: l_moving = M @ l_fixed_hom
    landmarks_fixed = np.array([
        [150, 150], [350, 350], [400, 400], [150, 350], [350, 150]
    ], dtype=np.float32)
    
    landmarks_fixed_hom = np.hstack([landmarks_fixed, np.ones((5, 1))])
    landmarks_moving = (M @ landmarks_fixed_hom.T).T
    
    return img, moving, angle, tx, ty, scale, landmarks_fixed, landmarks_moving

def test_coarse_angle_search():
    img, moving, angle, tx, ty, scale, _, _ = create_synthetic_pair(None)
    fixed_od = compute_od(img)
    moving_od = compute_od(moving)
    
    angles = np.arange(0, 360, 5.0).tolist()
    candidates = coarse_angle_search(fixed_od, moving_od, angles, top_k=5)
    
    # One of the candidates should be close to the true angle
    found = False
    for cand in candidates:
        if abs(cand["angle"] - (-angle)) < 6.0 or abs(cand["angle"] - (360 - angle)) < 6.0:
            found = True
            break
    assert found, f"Coarse angle search failed for {angle} deg"
    assert len(candidates) == 5

    # 137 deg case
    angle2 = 137.0
    M = cv2.getRotationMatrix2D((256, 256), angle2, 1.0)
    moving2 = cv2.warpAffine(img, M, (512, 512), borderValue=255)
    moving2_od = compute_od(moving2)
    candidates2 = coarse_angle_search(fixed_od, moving2_od, angles, top_k=5)
    found2 = False
    for cand in candidates2:
        if abs(cand["angle"] - (-angle2)) < 6.0 or abs(cand["angle"] - (360 - angle2)) < 6.0:
            found2 = True
            break
    assert found2, f"Coarse angle search failed for {angle2} deg"

def test_full_registration_synthetic(tmp_path):
    img, moving, true_angle, true_tx, true_ty, true_scale, l_fixed, l_moving = create_synthetic_pair(tmp_path)
    
    # Create masks
    fixed_mask = (img < 250).astype(np.uint8) * 255
    moving_mask = (moving < 250).astype(np.uint8) * 255
    
    # MSE Check Before
    mse_before = np.mean((img.astype(float) - moving.astype(float))**2)
    
    # Stage 1: Similarity registration
    aligned_sim, transform_sim, qc_sim = register_pair_elastix(
        img, moving,
        fixed_mask=fixed_mask,
        moving_mask=moving_mask,
        initial_transform=None,
        spacing=1.0,
        use_affine=False,
        background_value=255.0,
        metric="AdvancedMeanSquares"
    )
    
    # Stage 2: Affine registration
    aligned, transform, qc = register_pair_elastix(
        img, moving,
        fixed_mask=fixed_mask,
        moving_mask=moving_mask,
        initial_transform=None,
        spacing=1.0,
        use_affine=True,
        background_value=255.0,
        metric="AdvancedMeanSquares"
    )
    
    # MSE Check After (over validity mask)
    transform_copy = itk.ParameterObject.New()
    for i in range(transform.GetNumberOfParameterMaps()):
        m = transform.GetParameterMap(i)
        m["DefaultPixelValue"] = ["0"]
        transform_copy.AddParameterMap(m)

    ones_itk = itk.image_view_from_array(np.ones_like(img, dtype=np.float32))
    valid_mask_itk = itk.transformix_filter(
        ones_itk,
        transform_parameter_object=transform_copy
    )
    valid_mask_arr = itk.array_from_image(valid_mask_itk) > 0.99
    valid_fraction = float(valid_mask_arr.mean())
    print(f"Valid fraction: {valid_fraction:.3f}")
    assert valid_fraction < 1.0

    mse_before = np.mean((img[valid_mask_arr].astype(float) - moving[valid_mask_arr].astype(float))**2)
    mse_after = np.mean((img[valid_mask_arr].astype(float) - aligned[valid_mask_arr].astype(float))**2)
    
    print("aligned dtype/min/max:", aligned.dtype, aligned.min(), aligned.max())
    print("fraction exactly 0:", float((aligned == 0).mean()))
    print("recovered transform:", transform)
    print("true: angle", true_angle, "tx", true_tx, "ty", true_ty, "scale", true_scale)
    
    # Registration should improve MSE
    assert mse_after < mse_before
    
    # Landmark TRE Check
    # Fixed: Elastix transforms fixed points to moving image space.
    # Convention docstring: itk-elastix is fixed->moving.
    # Angle sign in Elastix SimilarityTransform is opposite to cv2.getRotationMatrix2D.
    l_fixed_transformed = transform_points(l_fixed, transform, img)
    errors = np.linalg.norm(l_moving - l_fixed_transformed, axis=1)
    tre = np.mean(errors)
    print(f"TRE via Transformix: {tre:.3f}")
    assert tre < 1.0
    
    # Registration should improve MSE
    assert mse_after < mse_before
    
    # angle should match (Elastix convention)
    params_sim = [float(p) for p in transform.GetParameterMap(0)["TransformParameters"]]
    rec_scale = params_sim[0]
    rec_angle = np.degrees(params_sim[1])
    print(f"Recovered Sim: scale={rec_scale:.3f}, angle={rec_angle:.3f}")

    assert abs(rec_angle - (-true_angle)) < 0.3
    assert abs(rec_scale - true_scale) < 0.05
    
    # Translation check
    rec_tx, rec_ty = params_sim[2], params_sim[3]
    # For synthetic case with rotation around 0,0 and translation tx, ty
    # Elastix transform maps fixed to moving.
    # If moving = rotate(fixed, theta) + T, then fixed = rotate_back(moving - T)
    # itk-elastix: moving_coord = T(fixed_coord)
    # So moving_coord = R * fixed_coord + T_elastix
    # Our synthetic: moving = warpAffine(img, M)
    # M = [ R | T ]
    # So moving_coord = R * fixed_coord + T
    # Thus rec_tx, rec_ty should match true_tx, true_ty if CenterOfRotation is 0,0.
    assert abs(rec_tx - true_tx) < 1.0
    assert abs(rec_ty - true_ty) < 1.0

def test_registration_inverted_contrast(tmp_path):
    img, moving, true_angle, true_tx, true_ty, true_scale, l_fixed, l_moving = create_synthetic_pair(tmp_path)
    
    # Invert contrast of moving image
    moving_inv = 255 - moving
    
    # Run registration with MI (default)
    aligned, transform, qc = register_pair_elastix(
        img, moving_inv,
        initial_transform=None,
        spacing=1.0,
        use_affine=False,
        background_value=255.0,
        metric="AdvancedMattesMutualInformation"
    )
    
    # TRE via transformix
    l_fixed_transformed = transform_points(l_fixed, transform, img)
    errors = np.linalg.norm(l_moving - l_fixed_transformed, axis=1)
    tre = np.mean(errors)
    print(f"TRE MI via Transformix: {tre:.3f}")
    assert tre < 1.0

def test_calculate_tre():
    l_fixed = np.array([[0, 0], [10, 0], [0, 10]], dtype=np.float32)
    l_moving = np.array([[0, 0], [10, 0], [0, 10]], dtype=np.float32)
    M = np.eye(2, 3)
    M[0, 2] = 1.0 # shift x by 1
    
    tre = calculate_tre(l_fixed, l_moving, M)
    assert abs(tre - 1.0) < 1e-5
