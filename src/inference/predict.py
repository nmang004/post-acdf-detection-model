"""
Inference pipeline for infection prediction.
Includes single image prediction, batch prediction, and uncertainty estimation.
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2
from PIL import Image
import pydicom


class InfectionPredictor:
    """Main prediction class for infection risk assessment."""

    def __init__(
        self,
        model: nn.Module,
        config: Dict,
        device: str = 'cuda',
        uncertainty_estimation: bool = False
    ):
        """
        Args:
            model: Trained PyTorch model
            config: Configuration dictionary
            device: Device to run inference on
            uncertainty_estimation: Enable uncertainty estimation
        """
        self.model = model.to(device)
        self.model.eval()
        self.config = config
        self.device = device
        self.uncertainty_estimation = uncertainty_estimation

        # Preprocessing
        from src.data.preprocessing import XRayPreprocessor
        self.preprocessor = XRayPreprocessor(config.get('preprocessing', {}))

        # Risk levels
        self.risk_levels = config.get('inference', {}).get('risk_levels', {
            'low': [0.0, 0.3],
            'medium': [0.3, 0.7],
            'high': [0.7, 1.0]
        })

    def load_image(self, image_path: Union[str, Path]) -> np.ndarray:
        """
        Load image from file.

        Args:
            image_path: Path to image file

        Returns:
            Preprocessed image
        """
        image_path = Path(image_path)

        # Load based on file type
        if image_path.suffix.lower() in ['.dcm', '.dicom']:
            # DICOM
            ds = pydicom.dcmread(str(image_path))
            image = ds.pixel_array.astype(np.float32)
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=-1)
        else:
            # PNG/JPG
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = image.astype(np.float32)

        # Resize if needed
        target_size = self.config.get('data', {}).get('target_size', [512, 512])
        image = cv2.resize(image, (target_size[1], target_size[0]))

        # Normalize
        if image.max() > 1.0:
            image = image / 255.0

        # Preprocess
        image = self.preprocessor.preprocess(image)

        return image

    def predict_single(
        self,
        image: Union[str, Path, np.ndarray],
        return_uncertainty: bool = False
    ) -> Dict:
        """
        Predict infection probability for a single image.

        Args:
            image: Image path or numpy array
            return_uncertainty: Return uncertainty estimate

        Returns:
            Prediction dictionary
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = self.load_image(image)

        # Convert to tensor
        if isinstance(image, np.ndarray):
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
        else:
            image_tensor = image.unsqueeze(0)

        image_tensor = image_tensor.to(self.device)

        # Predict
        with torch.no_grad():
            if self.uncertainty_estimation and return_uncertainty:
                # MC Dropout for uncertainty
                prob, uncertainty = self._predict_with_uncertainty(image_tensor)
            else:
                output = self.model(image_tensor)
                prob = output.item() if output.dim() > 0 else output
                uncertainty = None

        # Determine risk level
        risk_level = self._get_risk_level(prob)

        result = {
            'probability': float(prob),
            'risk_level': risk_level,
            'prediction': 'Infection' if prob >= 0.5 else 'No Infection'
        }

        if uncertainty is not None:
            result['uncertainty'] = float(uncertainty)

        return result

    def _predict_with_uncertainty(
        self,
        image_tensor: torch.Tensor,
        n_samples: int = 10
    ) -> Tuple[float, float]:
        """
        Predict with uncertainty using MC Dropout.

        Args:
            image_tensor: Input image tensor
            n_samples: Number of forward passes

        Returns:
            (mean_probability, uncertainty)
        """
        # Enable dropout during inference
        self.model.train()

        predictions = []
        for _ in range(n_samples):
            with torch.no_grad():
                output = self.model(image_tensor)
                predictions.append(output.item())

        self.model.eval()

        # Calculate mean and std
        mean_prob = np.mean(predictions)
        uncertainty = np.std(predictions)

        return mean_prob, uncertainty

    def _get_risk_level(self, probability: float) -> str:
        """Get risk level based on probability."""
        for level, (low, high) in self.risk_levels.items():
            if low <= probability < high:
                return level
        return 'high'  # Default to high if >= 0.7

    def predict_batch(
        self,
        image_paths: List[Union[str, Path]],
        batch_size: int = 8
    ) -> List[Dict]:
        """
        Predict for a batch of images.

        Args:
            image_paths: List of image paths
            batch_size: Batch size for inference

        Returns:
            List of prediction dictionaries
        """
        results = []

        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = []

            # Load images
            for path in batch_paths:
                image = self.load_image(path)
                batch_images.append(image)

            # Stack into batch
            batch_tensor = torch.stack([
                torch.from_numpy(img).permute(2, 0, 1).float()
                for img in batch_images
            ]).to(self.device)

            # Predict
            with torch.no_grad():
                outputs = self.model(batch_tensor)

            # Process outputs
            for j, prob in enumerate(outputs):
                prob_value = prob.item() if prob.dim() > 0 else prob
                risk_level = self._get_risk_level(prob_value)

                results.append({
                    'image_path': str(batch_paths[j]),
                    'probability': float(prob_value),
                    'risk_level': risk_level,
                    'prediction': 'Infection' if prob_value >= 0.5 else 'No Infection'
                })

        return results

    def generate_gradcam(
        self,
        image: Union[str, Path, np.ndarray],
        target_layer: Optional[nn.Module] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate Grad-CAM heatmap.

        Args:
            image: Input image
            target_layer: Target layer for Grad-CAM (default: last conv layer)

        Returns:
            (original_image, heatmap)
        """
        from src.evaluation.visualization import GradCAM

        # Load image
        if isinstance(image, (str, Path)):
            original_image = self.load_image(image)
        else:
            original_image = image

        # Get target layer
        if target_layer is None:
            # Find last conv layer
            for module in reversed(list(self.model.modules())):
                if isinstance(module, nn.Conv2d):
                    target_layer = module
                    break

        # Create Grad-CAM
        gradcam = GradCAM(self.model, target_layer)

        # Prepare image
        image_tensor = torch.from_numpy(original_image).permute(2, 0, 1).unsqueeze(0).float()
        image_tensor = image_tensor.to(self.device)

        # Generate CAM
        heatmap = gradcam.generate_cam(image_tensor)

        return original_image, heatmap


class EnsemblePredictor:
    """Ensemble prediction using multiple models."""

    def __init__(
        self,
        models: List[nn.Module],
        config: Dict,
        device: str = 'cuda',
        weights: Optional[List[float]] = None
    ):
        """
        Args:
            models: List of trained models
            config: Configuration
            device: Device
            weights: Optional weights for each model
        """
        self.predictors = [
            InfectionPredictor(model, config, device)
            for model in models
        ]

        self.weights = weights or [1.0 / len(models)] * len(models)

    def predict_single(self, image: Union[str, Path, np.ndarray]) -> Dict:
        """
        Ensemble prediction for single image.

        Args:
            image: Input image

        Returns:
            Ensemble prediction
        """
        predictions = []
        for predictor in self.predictors:
            result = predictor.predict_single(image)
            predictions.append(result['probability'])

        # Weighted average
        ensemble_prob = sum(w * p for w, p in zip(self.weights, predictions))

        # Calculate uncertainty as variance
        uncertainty = np.var(predictions)

        # Get risk level
        risk_level = self.predictors[0]._get_risk_level(ensemble_prob)

        return {
            'probability': float(ensemble_prob),
            'uncertainty': float(uncertainty),
            'risk_level': risk_level,
            'prediction': 'Infection' if ensemble_prob >= 0.5 else 'No Infection',
            'individual_predictions': predictions
        }


def load_trained_model(checkpoint_path: str, config: Dict, device: str = 'cuda') -> nn.Module:
    """
    Load trained model from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint
        config: Model configuration
        device: Device

    Returns:
        Loaded model
    """
    from src.models.base_model import create_model

    # Create model
    model = create_model(config['model'])

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    model.to(device)
    model.eval()

    print(f"Model loaded from {checkpoint_path}")

    return model


if __name__ == "__main__":
    # Example usage
    import yaml

    # Load config
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Load model
    model = load_trained_model('models/saved_models/best_model.pth', config)

    # Create predictor
    predictor = InfectionPredictor(model, config, device='cuda')

    # Predict single image (example)
    # result = predictor.predict_single('path/to/xray.png')
    # print(result)

    print("Inference module ready!")
