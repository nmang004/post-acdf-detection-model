"""
Visualization utilities for model evaluation.
Includes ROC curves, Grad-CAM, attention maps, and more.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, auc
import torch
import torch.nn.functional as F
from typing import Optional, Tuple, List
import cv2
from pathlib import Path


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None,
    title: str = 'ROC Curve'
):
    """
    Plot ROC curve.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        save_path: Path to save figure
        title: Plot title
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None,
    title: str = 'Precision-Recall Curve'
):
    """
    Plot Precision-Recall curve.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        save_path: Path to save figure
        title: Plot title
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred)
    pr_auc = auc(recall, precision)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"PR curve saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
    save_path: Optional[str] = None,
    title: str = 'Confusion Matrix'
):
    """
    Plot confusion matrix.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        threshold: Classification threshold
        save_path: Path to save figure
        title: Plot title
    """
    y_pred_binary = (y_pred >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred_binary)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(title)
    plt.xticks([0.5, 1.5], ['Negative', 'Positive'])
    plt.yticks([0.5, 1.5], ['Negative', 'Positive'])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_calibration_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
    save_path: Optional[str] = None,
    title: str = 'Calibration Curve'
):
    """
    Plot calibration curve.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        n_bins: Number of bins
        save_path: Path to save figure
        title: Plot title
    """
    from sklearn.calibration import calibration_curve

    fraction_positives, mean_predicted = calibration_curve(
        y_true, y_pred, n_bins=n_bins, strategy='uniform'
    )

    plt.figure(figsize=(8, 6))
    plt.plot(mean_predicted, fraction_positives, marker='o', label='Model')
    plt.plot([0, 1], [0, 1], linestyle='--', label='Perfect calibration')
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Calibration curve saved to {save_path}")
    else:
        plt.show()

    plt.close()


class GradCAM:
    """Grad-CAM for visualization of model attention."""

    def __init__(self, model: torch.nn.Module, target_layer):
        """
        Args:
            model: PyTorch model
            target_layer: Target layer for Grad-CAM
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        """Save forward activation."""
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        """Save backward gradient."""
        self.gradients = grad_output[0].detach()

    def generate_cam(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: Input image tensor
            class_idx: Target class index (for multi-class)

        Returns:
            CAM heatmap
        """
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)

        # Backward pass
        self.model.zero_grad()
        if class_idx is None:
            output.backward()
        else:
            output[0, class_idx].backward()

        # Get gradients and activations
        gradients = self.gradients[0]
        activations = self.activations[0]

        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2), keepdim=True)

        # Weighted combination of activation maps
        cam = (weights * activations).sum(dim=0)

        # ReLU
        cam = F.relu(cam)

        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.cpu().numpy()

    def overlay_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET
    ) -> np.ndarray:
        """
        Overlay heatmap on image.

        Args:
            image: Original image (H, W, 3)
            heatmap: CAM heatmap (H', W')
            alpha: Overlay alpha
            colormap: OpenCV colormap

        Returns:
            Overlaid image
        """
        # Resize heatmap to image size
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))

        # Apply colormap
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), colormap)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Ensure image is uint8
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)

        # Overlay
        overlaid = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)

        return overlaid


def visualize_predictions(
    images: List[np.ndarray],
    true_labels: List[int],
    pred_probs: List[float],
    heatmaps: Optional[List[np.ndarray]] = None,
    save_dir: Optional[str] = None,
    max_images: int = 10
):
    """
    Visualize predictions with images and heatmaps.

    Args:
        images: List of images
        true_labels: List of ground truth labels
        pred_probs: List of predicted probabilities
        heatmaps: List of Grad-CAM heatmaps (optional)
        save_dir: Directory to save visualizations
        max_images: Maximum number of images to visualize
    """
    n_images = min(len(images), max_images)
    n_cols = 2 if heatmaps is None else 3

    fig, axes = plt.subplots(n_images, n_cols, figsize=(n_cols * 4, n_images * 3))

    if n_images == 1:
        axes = axes.reshape(1, -1)

    for i in range(n_images):
        # Original image
        ax = axes[i, 0] if n_images > 1 else axes[0]
        ax.imshow(images[i])
        ax.set_title(f'Ground Truth: {true_labels[i]}\nPred: {pred_probs[i]:.3f}')
        ax.axis('off')

        # Prediction bar
        ax = axes[i, 1] if n_images > 1 else axes[1]
        ax.barh([0], [pred_probs[i]], color='green' if pred_probs[i] >= 0.5 else 'red')
        ax.set_xlim([0, 1])
        ax.set_yticks([])
        ax.set_xlabel('Infection Probability')

        # Heatmap overlay
        if heatmaps is not None and n_cols == 3:
            ax = axes[i, 2] if n_images > 1 else axes[2]
            gradcam = GradCAM(None, None)
            overlaid = gradcam.overlay_heatmap(images[i], heatmaps[i])
            ax.imshow(overlaid)
            ax.set_title('Grad-CAM')
            ax.axis('off')

    plt.tight_layout()

    if save_dir:
        save_path = Path(save_dir) / 'predictions_visualization.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Predictions visualization saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_training_history(history: dict, save_path: Optional[str] = None):
    """
    Plot training history.

    Args:
        history: Training history dictionary
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # AUC
    if 'val_auc' in history:
        axes[0, 1].plot(history['val_auc'], label='Val AUC', color='green')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('AUC')
        axes[0, 1].set_title('Validation AUC')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)

    # Learning rate
    if 'learning_rate' in history:
        axes[1, 0].plot(history['learning_rate'], color='orange')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(alpha=0.3)

    # Combined metrics
    axes[1, 1].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history saved to {save_path}")
    else:
        plt.show()

    plt.close()


if __name__ == "__main__":
    # Test visualization functions
    np.random.seed(42)

    # Generate dummy data
    n_samples = 100
    y_true = np.random.randint(0, 2, n_samples)
    y_pred = np.random.rand(n_samples)

    # Plot ROC curve
    plot_roc_curve(y_true, y_pred, save_path='test_roc.png')

    # Plot PR curve
    plot_precision_recall_curve(y_true, y_pred, save_path='test_pr.png')

    # Plot confusion matrix
    plot_confusion_matrix(y_true, y_pred, save_path='test_cm.png')

    print("Visualization test complete!")
