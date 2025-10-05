"""
Loss functions for infection prediction model.
Includes weighted BCE, Focal Loss, and multi-task losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        """
        Args:
            alpha: Weighting factor for class balance
            gamma: Focusing parameter for hard examples
            reduction: 'mean', 'sum', or 'none'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Predicted probabilities (after sigmoid)
            targets: Ground truth labels (0 or 1)

        Returns:
            Focal loss
        """
        # BCE loss
        bce_loss = F.binary_cross_entropy(inputs, targets, reduction='none')

        # p_t
        p_t = inputs * targets + (1 - inputs) * (1 - targets)

        # Alpha weighting
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # Focal term
        focal_weight = alpha_t * (1 - p_t) ** self.gamma

        # Focal loss
        focal_loss = focal_weight * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class WeightedBCELoss(nn.Module):
    """Weighted Binary Cross-Entropy Loss for class imbalance."""

    def __init__(self, pos_weight: float = 1.0, label_smoothing: float = 0.0):
        """
        Args:
            pos_weight: Weight for positive class
            label_smoothing: Label smoothing factor
        """
        super(WeightedBCELoss, self).__init__()
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Predicted probabilities
            targets: Ground truth labels

        Returns:
            Weighted BCE loss
        """
        # Apply label smoothing
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        # Weighted BCE
        loss = F.binary_cross_entropy(
            inputs,
            targets,
            weight=None,
            reduction='none'
        )

        # Apply class weights
        weight = targets * self.pos_weight + (1 - targets) * 1.0
        loss = loss * weight

        return loss.mean()


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation tasks (e.g., ROI segmentation).
    """

    def __init__(self, smooth: float = 1.0):
        """
        Args:
            smooth: Smoothing factor to avoid division by zero
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Predicted segmentation mask
            targets: Ground truth mask

        Returns:
            Dice loss
        """
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        intersection = (inputs * targets).sum()
        dice_coeff = (2. * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)

        return 1 - dice_coeff


class CombinedLoss(nn.Module):
    """Combined loss for multi-task learning."""

    def __init__(
        self,
        loss_weights: dict = None,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        pos_weight: float = 1.0
    ):
        """
        Args:
            loss_weights: Dictionary with weights for each loss component
            focal_alpha: Alpha for focal loss
            focal_gamma: Gamma for focal loss
            pos_weight: Positive class weight
        """
        super(CombinedLoss, self).__init__()

        self.loss_weights = loss_weights or {
            'infection': 1.0,
            'density': 0.5
        }

        self.infection_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.density_loss = nn.MSELoss()

    def forward(self, predictions: dict, targets: dict) -> dict:
        """
        Args:
            predictions: Dictionary with 'infection' and 'density' predictions
            targets: Dictionary with 'infection' and 'density' ground truth

        Returns:
            Dictionary with total loss and individual losses
        """
        losses = {}

        # Infection loss
        if 'infection' in predictions and 'infection' in targets:
            losses['infection'] = self.infection_loss(predictions['infection'], targets['infection'])

        # Density loss
        if 'density' in predictions and 'density' in targets:
            losses['density'] = self.density_loss(predictions['density'], targets['density'])

        # Total weighted loss
        total_loss = sum(
            self.loss_weights.get(k, 1.0) * v for k, v in losses.items()
        )

        losses['total'] = total_loss

        return losses


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for handling class imbalance.
    Focuses on hard positives and easy negatives.
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        eps: float = 1e-8
    ):
        super(AsymmetricLoss, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Predicted probabilities
            targets: Ground truth labels

        Returns:
            Asymmetric loss
        """
        # Clipping
        inputs_pos = inputs.clamp(min=self.eps, max=1 - self.eps)
        inputs_neg = inputs.clamp(min=self.clip, max=1 - self.eps)

        # Positive loss
        pos_loss = -targets * torch.log(inputs_pos) * (1 - inputs_pos) ** self.gamma_pos

        # Negative loss
        neg_loss = -(1 - targets) * torch.log(1 - inputs_neg) * inputs_neg ** self.gamma_neg

        loss = pos_loss + neg_loss

        return loss.mean()


def create_loss_function(config: dict) -> nn.Module:
    """
    Factory function to create loss function based on config.

    Args:
        config: Loss configuration from config file

    Returns:
        Loss function
    """
    loss_name = config.get('name', 'focal_loss').lower()

    if loss_name == 'focal_loss':
        return FocalLoss(
            alpha=config.get('focal_alpha', 0.25),
            gamma=config.get('focal_gamma', 2.0)
        )

    elif loss_name == 'weighted_bce':
        # Calculate pos_weight from config
        pos_weight = config.get('positive_class_weight', 1.0)
        return WeightedBCELoss(
            pos_weight=pos_weight,
            label_smoothing=config.get('label_smoothing', 0.0)
        )

    elif loss_name == 'binary_cross_entropy':
        label_smoothing = config.get('label_smoothing', 0.0)
        return lambda pred, target: F.binary_cross_entropy(
            pred,
            target * (1 - label_smoothing) + 0.5 * label_smoothing
        )

    elif loss_name == 'asymmetric_loss':
        return AsymmetricLoss(
            gamma_neg=config.get('gamma_neg', 4.0),
            gamma_pos=config.get('gamma_pos', 1.0)
        )

    elif loss_name == 'combined':
        return CombinedLoss(
            focal_alpha=config.get('focal_alpha', 0.25),
            focal_gamma=config.get('focal_gamma', 2.0),
            pos_weight=config.get('positive_class_weight', 1.0)
        )

    else:
        raise ValueError(f"Unsupported loss function: {loss_name}")


if __name__ == "__main__":
    # Test loss functions
    batch_size = 16

    # Dummy predictions and targets
    predictions = torch.rand(batch_size)  # Probabilities
    targets = torch.randint(0, 2, (batch_size,)).float()

    # Test Focal Loss
    focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
    loss_value = focal_loss(predictions, targets)
    print(f"Focal Loss: {loss_value.item():.4f}")

    # Test Weighted BCE
    weighted_bce = WeightedBCELoss(pos_weight=3.0)
    loss_value = weighted_bce(predictions, targets)
    print(f"Weighted BCE Loss: {loss_value.item():.4f}")

    # Test Asymmetric Loss
    asym_loss = AsymmetricLoss()
    loss_value = asym_loss(predictions, targets)
    print(f"Asymmetric Loss: {loss_value.item():.4f}")
