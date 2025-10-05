"""
ROI (Region of Interest) detection for pre-vertebral soft tissue.
Uses object detection or segmentation to localize the region.
"""

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from typing import Dict, List, Tuple


class ROIDetector(nn.Module):
    """
    ROI detector using Faster R-CNN for pre-vertebral soft tissue localization.
    """

    def __init__(self, config: Dict):
        super(ROIDetector, self).__init__()

        self.config = config
        detector_type = config.get('type', 'faster_rcnn')

        if detector_type == 'faster_rcnn':
            self.model = self._build_faster_rcnn()
        else:
            raise ValueError(f"Unsupported detector type: {detector_type}")

    def _build_faster_rcnn(self):
        """Build Faster R-CNN model."""
        # Load pre-trained model
        model = fasterrcnn_resnet50_fpn(pretrained=True)

        # Get number of input features for classifier
        in_features = model.roi_heads.box_predictor.cls_score.in_features

        # Replace the pre-trained head with a new one
        # We have 2 classes: background and pre-vertebral tissue
        num_classes = 2
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

        return model

    def forward(self, images, targets=None):
        """
        Forward pass.

        Args:
            images: List of images (Tensor)
            targets: List of dicts with 'boxes' and 'labels' (for training)

        Returns:
            During training: dict of losses
            During inference: list of predictions
        """
        if self.training:
            # Training mode
            loss_dict = self.model(images, targets)
            return loss_dict
        else:
            # Inference mode
            predictions = self.model(images)
            return predictions

    def detect_roi(self, image: torch.Tensor, confidence_threshold: float = 0.5) -> Tuple[torch.Tensor, float]:
        """
        Detect ROI in a single image.

        Args:
            image: Input image tensor (C, H, W)
            confidence_threshold: Confidence threshold for detection

        Returns:
            Bounding box (x1, y1, x2, y2) and confidence score
        """
        self.eval()
        with torch.no_grad():
            predictions = self.model([image])

        # Get the highest confidence detection
        boxes = predictions[0]['boxes']
        scores = predictions[0]['scores']
        labels = predictions[0]['labels']

        # Filter by confidence and class (class 1 = pre-vertebral tissue)
        mask = (scores > confidence_threshold) & (labels == 1)

        if mask.sum() == 0:
            # No detection, return full image bbox
            h, w = image.shape[-2:]
            return torch.tensor([0, 0, w, h], dtype=torch.float32), 0.0

        # Get highest confidence detection
        filtered_boxes = boxes[mask]
        filtered_scores = scores[mask]

        best_idx = filtered_scores.argmax()
        best_box = filtered_boxes[best_idx]
        best_score = filtered_scores[best_idx].item()

        return best_box, best_score


class UNetSegmentation(nn.Module):
    """
    U-Net based segmentation for ROI detection.
    Alternative to object detection approach.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super(UNetSegmentation, self).__init__()

        # Encoder
        self.enc1 = self._conv_block(in_channels, 64)
        self.enc2 = self._conv_block(64, 128)
        self.enc3 = self._conv_block(128, 256)
        self.enc4 = self._conv_block(256, 512)

        # Bottleneck
        self.bottleneck = self._conv_block(512, 1024)

        # Decoder
        self.dec4 = self._upconv_block(1024, 512)
        self.dec3 = self._upconv_block(512, 256)
        self.dec2 = self._upconv_block(256, 128)
        self.dec1 = self._upconv_block(128, 64)

        # Output
        self.out = nn.Conv2d(64, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

        # Pooling
        self.pool = nn.MaxPool2d(2, 2)

    def _conv_block(self, in_ch, out_ch):
        """Convolutional block."""
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def _upconv_block(self, in_ch, out_ch):
        """Upsampling block."""
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """Forward pass."""
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder with skip connections
        d4 = self.dec4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self._conv_block(1024, 512)(d4)

        d3 = self.dec3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self._conv_block(512, 256)(d3)

        d2 = self.dec2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self._conv_block(256, 128)(d2)

        d1 = self.dec1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self._conv_block(128, 64)(d1)

        # Output
        out = self.out(d1)
        out = self.sigmoid(out)

        return out

    def get_roi_from_mask(self, mask: torch.Tensor, threshold: float = 0.5) -> Tuple[int, int, int, int]:
        """
        Extract bounding box from segmentation mask.

        Args:
            mask: Segmentation mask (H, W)
            threshold: Threshold for binary mask

        Returns:
            Bounding box (x1, y1, x2, y2)
        """
        binary_mask = (mask > threshold).float()

        # Find non-zero pixels
        nonzero = torch.nonzero(binary_mask)

        if len(nonzero) == 0:
            # No ROI found, return full image
            h, w = mask.shape
            return (0, 0, w, h)

        # Get bounding box
        y_min = nonzero[:, 0].min().item()
        y_max = nonzero[:, 0].max().item()
        x_min = nonzero[:, 1].min().item()
        x_max = nonzero[:, 1].max().item()

        return (x_min, y_min, x_max, y_max)


class ROIExtractorModule(nn.Module):
    """
    Combined module that detects ROI and crops the image.
    """

    def __init__(self, roi_detector: nn.Module):
        super(ROIExtractorModule, self).__init__()
        self.roi_detector = roi_detector

    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, Tuple]:
        """
        Detect and extract ROI.

        Args:
            image: Input image (C, H, W)

        Returns:
            Cropped ROI and bounding box
        """
        # Detect ROI
        if isinstance(self.roi_detector, ROIDetector):
            bbox, score = self.roi_detector.detect_roi(image)
            x1, y1, x2, y2 = bbox.int().tolist()

        elif isinstance(self.roi_detector, UNetSegmentation):
            mask = self.roi_detector(image.unsqueeze(0)).squeeze()
            x1, y1, x2, y2 = self.roi_detector.get_roi_from_mask(mask)

        else:
            raise ValueError("Unknown ROI detector type")

        # Crop image
        roi = image[:, y1:y2, x1:x2]

        # Resize to standard size if needed
        if roi.shape[-2] > 0 and roi.shape[-1] > 0:
            roi = torch.nn.functional.interpolate(
                roi.unsqueeze(0),
                size=(224, 224),
                mode='bilinear',
                align_corners=False
            ).squeeze(0)
        else:
            # Invalid ROI, return original
            roi = image

        return roi, (x1, y1, x2, y2)


def create_roi_detector(config: Dict) -> nn.Module:
    """
    Factory function to create ROI detector.

    Args:
        config: ROI detector configuration

    Returns:
        ROI detector model
    """
    detector_type = config.get('type', 'faster_rcnn')

    if detector_type == 'faster_rcnn':
        return ROIDetector(config)
    elif detector_type == 'unet':
        return UNetSegmentation()
    else:
        raise ValueError(f"Unsupported detector type: {detector_type}")


if __name__ == "__main__":
    # Test ROI detector
    config = {
        'type': 'faster_rcnn',
        'backbone': 'resnet50',
        'confidence_threshold': 0.5
    }

    detector = create_roi_detector(config)
    print(detector)

    # Test forward pass
    dummy_image = torch.randn(3, 512, 512)
    bbox, score = detector.detect_roi(dummy_image)
    print(f"Detected bbox: {bbox}, score: {score}")
