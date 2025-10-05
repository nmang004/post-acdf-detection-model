"""
Data augmentation pipelines for cervical spine X-ray images.
Uses Albumentations for efficient augmentation.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from typing import Dict


def get_training_augmentation(config: Dict):
    """
    Get training augmentation pipeline.

    Args:
        config: Augmentation configuration from config file

    Returns:
        Albumentations composition
    """
    aug_config = config.get('train', {})

    if not aug_config.get('enabled', False):
        # No augmentation, just convert to tensor
        return A.Compose([
            ToTensorV2()
        ])

    transforms = []

    # Geometric transforms (with anatomical constraints)
    if aug_config.get('horizontal_flip', 0) > 0:
        transforms.append(
            A.HorizontalFlip(p=aug_config['horizontal_flip'])
        )

    if aug_config.get('rotation_range', 0) > 0:
        transforms.append(
            A.Rotate(
                limit=aug_config['rotation_range'],
                interpolation=cv2.INTER_LINEAR,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.5
            )
        )

    if aug_config.get('shift_range', 0) > 0:
        shift = aug_config['shift_range']
        transforms.append(
            A.ShiftScaleRotate(
                shift_limit=shift,
                scale_limit=0,
                rotate_limit=0,
                interpolation=cv2.INTER_LINEAR,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.5
            )
        )

    if aug_config.get('zoom_range', 0) > 0:
        transforms.append(
            A.RandomScale(
                scale_limit=aug_config['zoom_range'],
                interpolation=cv2.INTER_LINEAR,
                p=0.5
            )
        )

    # Intensity transforms
    if aug_config.get('brightness_range'):
        br_min, br_max = aug_config['brightness_range']
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=(br_min - 1, br_max - 1),
                contrast_limit=0,
                p=0.5
            )
        )

    if aug_config.get('contrast_range'):
        cr_min, cr_max = aug_config['contrast_range']
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=0,
                contrast_limit=(cr_min - 1, cr_max - 1),
                p=0.5
            )
        )

    # Noise
    if aug_config.get('gaussian_noise', 0) > 0:
        transforms.append(
            A.GaussNoise(
                var_limit=(0, aug_config['gaussian_noise']),
                p=0.3
            )
        )

    # Elastic transform (for subtle anatomical variations)
    if aug_config.get('elastic_transform', False):
        transforms.append(
            A.ElasticTransform(
                alpha=1,
                sigma=50,
                alpha_affine=50,
                interpolation=cv2.INTER_LINEAR,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.3
            )
        )

    # Additional medical imaging specific augmentations
    transforms.extend([
        # Random gamma correction
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),

        # Coarse dropout (simulate artifacts)
        A.CoarseDropout(
            max_holes=8,
            max_height=32,
            max_width=32,
            min_holes=1,
            min_height=8,
            min_width=8,
            p=0.2
        ),

        # Grid distortion (subtle)
        A.GridDistortion(
            num_steps=5,
            distort_limit=0.2,
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_CONSTANT,
            p=0.3
        )
    ])

    # Convert to tensor
    transforms.append(ToTensorV2())

    return A.Compose(transforms)


def get_validation_augmentation(config: Dict):
    """
    Get validation augmentation pipeline (usually just normalization).

    Args:
        config: Augmentation configuration

    Returns:
        Albumentations composition
    """
    # Validation typically has no augmentation
    return A.Compose([
        ToTensorV2()
    ])


def get_test_augmentation(config: Dict):
    """
    Get test augmentation pipeline.

    Args:
        config: Augmentation configuration

    Returns:
        Albumentations composition
    """
    # Test has no augmentation
    return A.Compose([
        ToTensorV2()
    ])


def get_tta_augmentation():
    """
    Get Test-Time Augmentation (TTA) transformations.

    Returns:
        List of Albumentations compositions for TTA
    """
    tta_transforms = [
        # Original
        A.Compose([ToTensorV2()]),

        # Horizontal flip
        A.Compose([
            A.HorizontalFlip(p=1.0),
            ToTensorV2()
        ]),

        # Slight rotation left
        A.Compose([
            A.Rotate(limit=(-5, -5), p=1.0),
            ToTensorV2()
        ]),

        # Slight rotation right
        A.Compose([
            A.Rotate(limit=(5, 5), p=1.0),
            ToTensorV2()
        ]),

        # Brightness adjustment
        A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0, p=1.0),
            ToTensorV2()
        ]),
    ]

    return tta_transforms


class SMOTEAugmentation:
    """SMOTE-based oversampling for minority class (infection cases)."""

    def __init__(self, n_neighbors: int = 5, sampling_strategy: float = 1.0):
        """
        Args:
            n_neighbors: Number of neighbors for SMOTE
            sampling_strategy: Ratio of minority to majority class after resampling
        """
        try:
            from imblearn.over_sampling import SMOTE
            self.smote = SMOTE(
                sampling_strategy=sampling_strategy,
                k_neighbors=n_neighbors,
                random_state=42
            )
        except ImportError:
            raise ImportError("imbalanced-learn is required for SMOTE. Install with: pip install imbalanced-learn")

    def fit_resample(self, X, y):
        """
        Apply SMOTE to resample data.

        Args:
            X: Features (flattened images)
            y: Labels

        Returns:
            Resampled X, y
        """
        return self.smote.fit_resample(X, y)


def create_mixed_augmentation(base_transforms: A.Compose, mix_prob: float = 0.5):
    """
    Create mixed augmentation with MixUp or CutMix.

    Args:
        base_transforms: Base augmentation pipeline
        mix_prob: Probability of applying mixing

    Returns:
        Augmentation pipeline with mixing
    """
    # Note: MixUp and CutMix are typically applied at batch level in training loop
    # This is a placeholder for reference
    return base_transforms


class BalancedBatchSampler:
    """Custom batch sampler for balanced batches."""

    def __init__(self, labels, batch_size: int, positive_ratio: float = 0.5):
        """
        Args:
            labels: List of binary labels
            batch_size: Batch size
            positive_ratio: Ratio of positive samples in each batch
        """
        import numpy as np

        self.batch_size = batch_size
        self.positive_ratio = positive_ratio

        # Split indices by class
        self.positive_indices = np.where(np.array(labels) == 1)[0]
        self.negative_indices = np.where(np.array(labels) == 0)[0]

        # Calculate samples per batch
        self.n_positive = int(batch_size * positive_ratio)
        self.n_negative = batch_size - self.n_positive

    def __iter__(self):
        import numpy as np

        # Shuffle indices
        np.random.shuffle(self.positive_indices)
        np.random.shuffle(self.negative_indices)

        # Create batches
        n_batches = min(
            len(self.positive_indices) // self.n_positive,
            len(self.negative_indices) // self.n_negative
        )

        for i in range(n_batches):
            batch_indices = []

            # Add positive samples
            pos_start = i * self.n_positive
            batch_indices.extend(self.positive_indices[pos_start:pos_start + self.n_positive])

            # Add negative samples
            neg_start = i * self.n_negative
            batch_indices.extend(self.negative_indices[neg_start:neg_start + self.n_negative])

            # Shuffle batch
            np.random.shuffle(batch_indices)

            yield batch_indices

    def __len__(self):
        return min(
            len(self.positive_indices) // self.n_positive,
            len(self.negative_indices) // self.n_negative
        )


if __name__ == "__main__":
    # Example usage
    import numpy as np

    # Sample config
    config = {
        'train': {
            'enabled': True,
            'horizontal_flip': 0.5,
            'rotation_range': 15,
            'shift_range': 0.1,
            'zoom_range': 0.1,
            'brightness_range': [0.8, 1.2],
            'contrast_range': [0.8, 1.2],
            'gaussian_noise': 0.01,
            'elastic_transform': True
        }
    }

    # Get augmentation pipeline
    train_aug = get_training_augmentation(config)

    # Test with dummy image
    dummy_image = np.random.rand(512, 512, 3).astype(np.float32)

    augmented = train_aug(image=dummy_image)
    print(f"Original shape: {dummy_image.shape}")
    print(f"Augmented tensor shape: {augmented['image'].shape}")
