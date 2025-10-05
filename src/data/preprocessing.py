"""
Preprocessing utilities for cervical spine X-ray images.
Includes CLAHE, windowing, denoising, and ROI extraction.
"""

import numpy as np
import cv2
from typing import Tuple, Optional, Dict
import torch
from scipy import ndimage


class XRayPreprocessor:
    """Preprocessing pipeline for X-ray images."""

    def __init__(self, config: Dict):
        """
        Args:
            config: Configuration dictionary with preprocessing settings
        """
        self.config = config

        # CLAHE settings
        if config.get('clahe', {}).get('enabled', False):
            clip_limit = config['clahe'].get('clip_limit', 2.0)
            tile_size = tuple(config['clahe'].get('tile_grid_size', [8, 8]))
            self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        else:
            self.clahe = None

        # Windowing settings
        self.use_windowing = config.get('windowing', {}).get('enabled', False)
        self.window_center = config.get('windowing', {}).get('window_center', 40)
        self.window_width = config.get('windowing', {}).get('window_width', 400)

        # Denoising settings
        self.denoise_enabled = config.get('denoise', {}).get('enabled', False)
        self.denoise_method = config.get('denoise', {}).get('method', 'bilateral')

        # Normalization settings
        self.norm_mean = config.get('normalization', {}).get('mean', [0.485, 0.456, 0.406])
        self.norm_std = config.get('normalization', {}).get('std', [0.229, 0.224, 0.225])

    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Contrast Limited Adaptive Histogram Equalization.

        Args:
            image: Input image (H, W, C) or (H, W)

        Returns:
            CLAHE-enhanced image
        """
        if self.clahe is None:
            return image

        # Handle multi-channel images
        if len(image.shape) == 3:
            # Apply CLAHE to each channel
            result = np.zeros_like(image)
            for i in range(image.shape[2]):
                channel = (image[:, :, i] * 255).astype(np.uint8)
                result[:, :, i] = self.clahe.apply(channel).astype(np.float32) / 255.0
            return result
        else:
            # Single channel
            img_uint8 = (image * 255).astype(np.uint8)
            return self.clahe.apply(img_uint8).astype(np.float32) / 255.0

    def apply_windowing(self, image: np.ndarray, center: Optional[float] = None,
                       width: Optional[float] = None) -> np.ndarray:
        """
        Apply windowing (level/width) to enhance soft tissue visibility.

        Args:
            image: Input image
            center: Window center (override config)
            width: Window width (override config)

        Returns:
            Windowed image
        """
        if not self.use_windowing:
            return image

        center = center or self.window_center
        width = width or self.window_width

        img_min = center - width / 2
        img_max = center + width / 2

        # Apply windowing
        windowed = np.clip(image, img_min, img_max)
        windowed = (windowed - img_min) / (img_max - img_min)

        return windowed

    def denoise_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply denoising to reduce image noise.

        Args:
            image: Input image

        Returns:
            Denoised image
        """
        if not self.denoise_enabled:
            return image

        # Convert to uint8 for some methods
        img_uint8 = (image * 255).astype(np.uint8)

        if self.denoise_method == 'bilateral':
            # Bilateral filter preserves edges
            if len(image.shape) == 3:
                denoised = cv2.bilateralFilter(img_uint8, 9, 75, 75)
            else:
                denoised = cv2.bilateralFilter(img_uint8, 9, 75, 75)

        elif self.denoise_method == 'gaussian':
            denoised = cv2.GaussianBlur(img_uint8, (5, 5), 0)

        elif self.denoise_method == 'median':
            denoised = cv2.medianBlur(img_uint8, 5)

        else:
            return image

        return denoised.astype(np.float32) / 255.0

    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image using ImageNet statistics or custom stats.

        Args:
            image: Input image (H, W, C) in range [0, 1]

        Returns:
            Normalized image
        """
        if len(image.shape) == 2:
            # Single channel - expand to 3 channels
            image = np.stack([image] * 3, axis=-1)

        # Normalize each channel
        normalized = np.zeros_like(image)
        for i in range(3):
            normalized[:, :, i] = (image[:, :, i] - self.norm_mean[i]) / self.norm_std[i]

        return normalized

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Full preprocessing pipeline.

        Args:
            image: Input image (H, W, C) or (H, W)

        Returns:
            Preprocessed image
        """
        # Ensure float32 and [0, 1] range
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0

        # Apply CLAHE
        image = self.apply_clahe(image)

        # Apply windowing (if applicable)
        image = self.apply_windowing(image)

        # Denoise
        image = self.denoise_image(image)

        # Normalize
        image = self.normalize_image(image)

        return image


class ROIExtractor:
    """Extract Region of Interest (pre-vertebral soft tissue) from cervical spine X-rays."""

    def __init__(self, roi_config: Dict):
        """
        Args:
            roi_config: ROI configuration from config file
        """
        self.method = roi_config.get('method', 'manual')
        self.vertebrae_levels = roi_config.get('vertebrae_levels', ['C2', 'C3', 'C4', 'C5', 'C6', 'C7'])
        self.roi_margin = roi_config.get('roi_margin', 10)

    def extract_roi_manual(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Extract ROI using manually provided bounding box.

        Args:
            image: Input image
            bbox: Bounding box (x, y, width, height)

        Returns:
            ROI cropped image
        """
        x, y, w, h = bbox

        # Add margin
        x = max(0, x - self.roi_margin)
        y = max(0, y - self.roi_margin)
        w = min(image.shape[1] - x, w + 2 * self.roi_margin)
        h = min(image.shape[0] - y, h + 2 * self.roi_margin)

        roi = image[y:y+h, x:x+w]
        return roi

    def detect_vertebrae_edges(self, image: np.ndarray) -> np.ndarray:
        """
        Detect vertebrae edges using edge detection.

        Args:
            image: Input X-ray image

        Returns:
            Edge map
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (image * 255).astype(np.uint8)

        # Apply Canny edge detection
        edges = cv2.Canny(gray, 50, 150)

        return edges

    def extract_roi_auto(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Automatically detect and extract pre-vertebral soft tissue ROI.

        Args:
            image: Input X-ray image

        Returns:
            ROI image and bounding box (x, y, w, h)
        """
        # Detect edges
        edges = self.detect_vertebrae_edges(image)

        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            # Return full image if no contours found
            return image, (0, 0, image.shape[1], image.shape[0])

        # Find the largest contour (likely vertebral column)
        largest_contour = max(contours, key=cv2.contourArea)

        # Get bounding box
        x, y, w, h = cv2.boundingRect(largest_contour)

        # Extract pre-vertebral region (anterior to vertebrae)
        # Assuming lateral view, pre-vertebral is to the left of vertebrae
        roi_x = max(0, x - w // 2)
        roi_w = w // 2

        roi = image[y:y+h, roi_x:roi_x+roi_w]
        bbox = (roi_x, y, roi_w, h)

        return roi, bbox

    def create_roi_mask(self, image_shape: Tuple[int, int], bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Create binary mask for ROI.

        Args:
            image_shape: (height, width) of the image
            bbox: Bounding box (x, y, w, h)

        Returns:
            Binary mask
        """
        mask = np.zeros(image_shape, dtype=np.uint8)
        x, y, w, h = bbox
        mask[y:y+h, x:x+w] = 1

        return mask


def measure_soft_tissue_density(roi: np.ndarray) -> Dict[str, float]:
    """
    Measure soft tissue density metrics from ROI.

    Args:
        roi: Region of interest image

    Returns:
        Dictionary of density metrics
    """
    # Convert to grayscale if needed
    if len(roi.shape) == 3:
        roi_gray = cv2.cvtColor((roi * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        roi_gray = (roi * 255).astype(np.uint8)

    metrics = {
        'mean_intensity': np.mean(roi_gray),
        'std_intensity': np.std(roi_gray),
        'median_intensity': np.median(roi_gray),
        'min_intensity': np.min(roi_gray),
        'max_intensity': np.max(roi_gray),
        'intensity_range': np.max(roi_gray) - np.min(roi_gray),
        'skewness': float(ndimage.measurements.label(roi_gray)[1]),  # Approximation
        'area': roi_gray.size
    }

    return metrics


if __name__ == "__main__":
    # Example usage
    import yaml

    # Load config
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Initialize preprocessor
    preprocessor = XRayPreprocessor(config['preprocessing'])

    # Load test image
    test_image = np.random.rand(512, 512, 3).astype(np.float32)

    # Preprocess
    processed = preprocessor.preprocess(test_image)

    print(f"Input shape: {test_image.shape}")
    print(f"Output shape: {processed.shape}")
    print(f"Output range: [{processed.min():.3f}, {processed.max():.3f}]")
