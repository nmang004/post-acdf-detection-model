"""
Base model architecture for infection prediction.
Supports multiple backbone architectures with transfer learning.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, List, Optional
from efficientnet_pytorch import EfficientNet


class AttentionModule(nn.Module):
    """Channel and spatial attention module."""

    def __init__(self, channels: int, reduction: int = 16):
        super(AttentionModule, self).__init__()

        # Channel attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

        # Spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel attention
        channel_att = self.channel_attention(x)
        x = x * channel_att

        # Spatial attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        spatial_att = self.spatial_attention(spatial_input)
        x = x * spatial_att

        return x


class InfectionClassifier(nn.Module):
    """
    Main infection prediction model.
    Uses CNN backbone with attention and classification head.
    """

    def __init__(self, config: Dict):
        super(InfectionClassifier, self).__init__()

        self.config = config
        self.architecture = config.get('architecture', 'resnet50')
        self.pretrained = config.get('pretrained', True)
        self.freeze_backbone = config.get('freeze_backbone', False)
        self.use_attention = config.get('use_attention', True)

        # Build backbone
        self.backbone, self.feature_dim = self._build_backbone()

        # Freeze backbone if specified
        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Attention module
        if self.use_attention:
            self.attention = AttentionModule(self.feature_dim)
        else:
            self.attention = nn.Identity()

        # Classification head
        self.classifier = self._build_classifier()

    def _build_backbone(self):
        """Build CNN backbone."""
        arch = self.architecture.lower()

        if arch == 'resnet50':
            model = models.resnet50(pretrained=self.pretrained)
            # Remove final FC layer
            modules = list(model.children())[:-2]  # Remove avgpool and fc
            backbone = nn.Sequential(*modules)
            feature_dim = 2048

        elif arch == 'resnet34':
            model = models.resnet34(pretrained=self.pretrained)
            modules = list(model.children())[:-2]
            backbone = nn.Sequential(*modules)
            feature_dim = 512

        elif arch == 'densenet121':
            model = models.densenet121(pretrained=self.pretrained)
            backbone = model.features
            feature_dim = 1024

        elif arch == 'efficientnet-b0':
            if self.pretrained:
                model = EfficientNet.from_pretrained('efficientnet-b0')
            else:
                model = EfficientNet.from_name('efficientnet-b0')
            # Extract features only
            backbone = model
            feature_dim = 1280

        elif arch == 'efficientnet-b3':
            if self.pretrained:
                model = EfficientNet.from_pretrained('efficientnet-b3')
            else:
                model = EfficientNet.from_name('efficientnet-b3')
            backbone = model
            feature_dim = 1536

        else:
            raise ValueError(f"Unsupported architecture: {arch}")

        return backbone, feature_dim

    def _build_classifier(self):
        """Build classification head."""
        hidden_dims = self.config.get('hidden_dims', [512, 256])
        dropout_rate = self.config.get('dropout_rate', 0.5)
        num_classes = self.config.get('num_classes', 1)

        layers = []

        # Global pooling
        layers.append(nn.AdaptiveAvgPool2d(1))
        layers.append(nn.Flatten())

        # Hidden layers
        in_features = self.feature_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_features, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate)
            ])
            in_features = hidden_dim

        # Output layer
        layers.append(nn.Linear(in_features, num_classes))

        # Activation
        output_activation = self.config.get('output_activation', 'sigmoid')
        if output_activation == 'sigmoid':
            layers.append(nn.Sigmoid())

        return nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass."""
        # Extract features
        if 'efficientnet' in self.architecture:
            features = self.backbone.extract_features(x)
        else:
            features = self.backbone(x)

        # Apply attention
        features = self.attention(features)

        # Classify
        output = self.classifier(features)

        return output.squeeze(-1)  # Remove last dimension for binary classification


class MultiTaskModel(nn.Module):
    """
    Multi-task learning model.
    Predicts both soft tissue density changes and infection probability.
    """

    def __init__(self, config: Dict):
        super(MultiTaskModel, self).__init__()

        self.config = config

        # Shared backbone
        base_config = config.copy()
        base_config['num_classes'] = 1  # Dummy
        self.shared_model = InfectionClassifier(base_config)

        # Get feature dimension after global pooling
        feature_dim = config.get('hidden_dims', [512, 256])[-1]

        # Density prediction head
        self.density_head = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),  # Predict density value
        )

        # Infection prediction head
        self.infection_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """Forward pass."""
        # Extract features through shared backbone (up to before final layer)
        features = self.shared_model.backbone(x)
        features = self.shared_model.attention(features)

        # Global pooling and flatten
        features = nn.AdaptiveAvgPool2d(1)(features)
        features = torch.flatten(features, 1)

        # Pass through shared layers
        for layer in self.shared_model.classifier[:-2]:  # Exclude final FC and activation
            if isinstance(layer, (nn.Linear, nn.ReLU, nn.Dropout)):
                features = layer(features)

        # Task-specific heads
        density_pred = self.density_head(features)
        infection_pred = self.infection_head(features)

        return {
            'density': density_pred.squeeze(-1),
            'infection': infection_pred.squeeze(-1)
        }


def create_model(config: Dict) -> nn.Module:
    """
    Factory function to create model based on config.

    Args:
        config: Model configuration

    Returns:
        Initialized model
    """
    if config.get('use_multi_task', False):
        model = MultiTaskModel(config)
    else:
        model = InfectionClassifier(config)

    return model


if __name__ == "__main__":
    # Test model creation
    config = {
        'architecture': 'resnet50',
        'pretrained': True,
        'freeze_backbone': False,
        'use_attention': True,
        'hidden_dims': [512, 256],
        'dropout_rate': 0.5,
        'num_classes': 1,
        'output_activation': 'sigmoid'
    }

    model = create_model(config)
    print(model)

    # Test forward pass
    dummy_input = torch.randn(2, 3, 512, 512)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
