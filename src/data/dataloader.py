"""
Data loader for cervical spine X-ray images and annotations.
Supports DICOM, PNG, and JPG formats with proper stratification.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
import pydicom
from PIL import Image
import cv2


class CervicalSpineDataset(Dataset):
    """Dataset class for cervical spine X-ray images."""

    def __init__(
        self,
        data_dir: str,
        annotations_file: str,
        transform=None,
        target_size: Tuple[int, int] = (512, 512),
        normalize: bool = True,
        is_training: bool = True
    ):
        """
        Args:
            data_dir: Directory containing image files
            annotations_file: CSV file with columns: image_id, image_path, infection_status, post_op_day, etc.
            transform: Albumentations transform pipeline
            target_size: Target image size (height, width)
            normalize: Whether to normalize images
            is_training: Whether this is training data (affects augmentation)
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.target_size = target_size
        self.normalize = normalize
        self.is_training = is_training

        # Load annotations
        self.annotations = pd.read_csv(annotations_file)

        # Verify all images exist
        self._verify_images()

    def _verify_images(self):
        """Verify that all images in annotations exist."""
        valid_indices = []
        for idx, row in self.annotations.iterrows():
            img_path = self.data_dir / row['image_path']
            if img_path.exists():
                valid_indices.append(idx)
            else:
                print(f"Warning: Image not found: {img_path}")

        self.annotations = self.annotations.iloc[valid_indices].reset_index(drop=True)
        print(f"Loaded {len(self.annotations)} valid images")

    def __len__(self) -> int:
        return len(self.annotations)

    def _load_image(self, image_path: Path) -> np.ndarray:
        """Load image from DICOM, PNG, or JPG format."""
        if image_path.suffix.lower() in ['.dcm', '.dicom']:
            # Load DICOM
            ds = pydicom.dcmread(str(image_path))
            image = ds.pixel_array.astype(np.float32)

            # Apply DICOM windowing if available
            if hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
                center = float(ds.WindowCenter)
                width = float(ds.WindowWidth)
                image = self._apply_window(image, center, width)

            # Convert to 3-channel if grayscale
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=-1)

        else:
            # Load PNG/JPG
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Failed to load image: {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = image.astype(np.float32)

        return image

    def _apply_window(self, image: np.ndarray, center: float, width: float) -> np.ndarray:
        """Apply windowing to DICOM image."""
        img_min = center - width // 2
        img_max = center + width // 2
        image = np.clip(image, img_min, img_max)
        image = (image - img_min) / (img_max - img_min) * 255.0
        return image

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Resize and normalize image."""
        # Resize
        image = cv2.resize(image, (self.target_size[1], self.target_size[0]))

        # Normalize to [0, 1]
        if image.max() > 1.0:
            image = image / 255.0

        return image

    def __getitem__(self, idx: int) -> Dict:
        """Get a single sample."""
        # Get annotation
        row = self.annotations.iloc[idx]

        # Load image
        img_path = self.data_dir / row['image_path']
        image = self._load_image(img_path)

        # Preprocess
        image = self._preprocess_image(image)

        # Apply augmentation/transform
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        # Convert to tensor
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).permute(2, 0, 1).float()

        # Get label
        label = torch.tensor(row['infection_status'], dtype=torch.float32)

        # Prepare metadata
        metadata = {
            'image_id': row['image_id'],
            'post_op_day': row.get('post_op_day', -1),
            'patient_id': row.get('patient_id', ''),
        }

        return {
            'image': image,
            'label': label,
            'metadata': metadata
        }


def create_data_splits(
    annotations_file: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    stratify_column: str = 'infection_status'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train/val/test sets with stratification.

    Args:
        annotations_file: Path to annotations CSV
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
        random_seed: Random seed for reproducibility
        stratify_column: Column to stratify on

    Returns:
        train_df, val_df, test_df
    """
    # Load annotations
    df = pd.read_csv(annotations_file)

    # First split: train+val vs test
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_ratio,
        random_state=random_seed,
        stratify=df[stratify_column]
    )

    # Second split: train vs val
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio_adjusted,
        random_state=random_seed,
        stratify=train_val_df[stratify_column]
    )

    print(f"Data split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    print(f"Train infection rate: {train_df[stratify_column].mean():.3f}")
    print(f"Val infection rate: {val_df[stratify_column].mean():.3f}")
    print(f"Test infection rate: {test_df[stratify_column].mean():.3f}")

    return train_df, val_df, test_df


def create_kfold_splits(
    annotations_file: str,
    n_folds: int = 5,
    random_seed: int = 42,
    stratify_column: str = 'infection_status'
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Create k-fold cross-validation splits.

    Args:
        annotations_file: Path to annotations CSV
        n_folds: Number of folds
        random_seed: Random seed
        stratify_column: Column to stratify on

    Returns:
        List of (train_df, val_df) tuples for each fold
    """
    df = pd.read_csv(annotations_file)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)

    folds = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(df, df[stratify_column])):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)

        print(f"Fold {fold_idx}: Train={len(train_df)}, Val={len(val_df)}")

        folds.append((train_df, val_df))

    return folds


def get_class_weights(annotations_file: str, column: str = 'infection_status') -> torch.Tensor:
    """Calculate class weights for imbalanced datasets."""
    df = pd.read_csv(annotations_file)
    class_counts = df[column].value_counts().sort_index()

    # Inverse frequency weighting
    total = len(df)
    weights = total / (len(class_counts) * class_counts.values)

    print(f"Class distribution: {class_counts.to_dict()}")
    print(f"Class weights: {weights}")

    return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Optional[Dataset] = None,
    batch_size: int = 16,
    num_workers: int = 4,
    pin_memory: bool = True
) -> Dict[str, DataLoader]:
    """
    Create train, validation, and test dataloaders.

    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        test_dataset: Test dataset (optional)
        batch_size: Batch size
        num_workers: Number of worker processes
        pin_memory: Pin memory for faster GPU transfer

    Returns:
        Dictionary with 'train', 'val', and optionally 'test' dataloaders
    """
    dataloaders = {
        'train': DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True  # Drop last incomplete batch
        ),
        'val': DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
    }

    if test_dataset is not None:
        dataloaders['test'] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )

    return dataloaders


if __name__ == "__main__":
    # Example usage
    annotations_file = "data/annotations/labels.csv"

    # Create splits
    train_df, val_df, test_df = create_data_splits(annotations_file)

    # Save splits
    train_df.to_csv("data/annotations/train_split.csv", index=False)
    val_df.to_csv("data/annotations/val_split.csv", index=False)
    test_df.to_csv("data/annotations/test_split.csv", index=False)

    print("Data splits saved successfully!")
