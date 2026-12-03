import itk
import numpy as np
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

def register_pair(
    fixed_image: np.ndarray,
    moving_image: np.ndarray,
    fixed_mask: Optional[np.ndarray] = None,
    moving_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, dict]:
    """
    Registers moving_image to fixed_image using itk-elastix.
    """
    fixed_itk = itk.image_view_from_array(fixed_image.astype(np.float32))
    moving_itk = itk.image_view_from_array(moving_image.astype(np.float32))

    parameter_object = itk.ParameterObject.New()

    # 1. Translation
    translation_params = parameter_object.GetDefaultParameterMap("translation")
    translation_params["MaximumNumberOfIterations"] = ["500"]
    translation_params["Metric"] = ["AdvancedMattesMutualInformation"]
    translation_params["AutomaticTransformInitialization"] = ["true"]
    translation_params["AutomaticTransformInitializationMethod"] = ["CenterOfGravity"]
    parameter_object.AddParameterMap(translation_params)

    # 2. Euler Transform
    euler_params = parameter_object.GetDefaultParameterMap("affine")
    euler_params["Transform"] = ["EulerTransform"]
    euler_params["MaximumNumberOfIterations"] = ["500"]
    euler_params["Metric"] = ["AdvancedMattesMutualInformation"]
    parameter_object.AddParameterMap(euler_params)

    # 3. Similarity Transform
    similarity_params = parameter_object.GetDefaultParameterMap("affine")
    similarity_params["Transform"] = ["SimilarityTransform"]
    similarity_params["MaximumNumberOfIterations"] = ["250"]
    similarity_params["Metric"] = ["AdvancedMattesMutualInformation"]
    parameter_object.AddParameterMap(similarity_params)

    try:
        result_image_itk, result_transform_parameters = itk.elastix_registration_method(
            fixed_itk, moving_itk,
            parameter_object=parameter_object
        )
    except Exception as e:
        logger.error(f"Registration failed: {e}")
        return moving_image, {}

    result_image = itk.array_from_image(result_image_itk)
    final_params = {}
    if result_transform_parameters.GetNumberOfParameterMaps() > 0:
        final_params = result_transform_parameters.GetParameterMap(result_transform_parameters.GetNumberOfParameterMaps() - 1)
    
    return result_image, final_params
