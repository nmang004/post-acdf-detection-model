"""
Model evaluation script for post-ACDF infection detection.
"""

import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm

from src.data.dataloader import CervicalSpineDataset, create_dataloaders
from src.data.augmentation import get_test_augmentation
from src.models.base_model import create_model
from src.evaluation.metrics import MetricsCalculator, calculate_confidence_intervals
from src.evaluation.visualization import (
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_confusion_matrix,
    plot_calibration_curve
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate infection detection model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, default=None,
                       help='Override data directory')
    parser.add_argument('--annotations', type=str, default=None,
                       help='Path to test annotations (default: test_split.csv)')
    parser.add_argument('--output_dir', type=str, default='results/evaluation',
                       help='Output directory for results')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for evaluation')

    return parser.parse_args()


def evaluate_model(
    model,
    dataloader,
    device,
    threshold=0.5,
    optimize_threshold=False
):
    """
    Evaluate model on dataset.

    Args:
        model: PyTorch model
        dataloader: Data loader
        device: Device
        threshold: Classification threshold
        optimize_threshold: Whether to optimize threshold

    Returns:
        (predictions, labels, metrics)
    """
    model.eval()

    all_predictions = []
    all_labels = []
    all_metadata = []

    print("Running inference...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            images = batch['image'].to(device)
            labels = batch['label'].to(device)

            # Forward pass
            outputs = model(images)

            # Store results
            all_predictions.append(outputs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_metadata.append(batch['metadata'])

    # Concatenate results
    predictions = np.concatenate(all_predictions)
    labels = np.concatenate(all_labels)

    # Calculate metrics
    print("\nCalculating metrics...")
    calculator = MetricsCalculator(threshold=threshold, optimize_threshold=optimize_threshold)
    metrics = calculator.calculate_all_metrics(
        labels,
        predictions,
        with_ci=True,
        n_bootstrap=1000
    )

    return predictions, labels, metrics, all_metadata


def main():
    """Main evaluation function."""
    args = parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Override config
    if args.data_dir:
        config['data']['raw_data_dir'] = args.data_dir
    if args.device:
        config['hardware']['device'] = args.device

    # Device
    device = config['hardware']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Load model
    print("Loading model...")
    model = create_model(config['model'])

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'N/A')}")

    # Load test data
    print("\nLoading test data...")
    annotations_file = args.annotations or 'data/annotations/test_split.csv'
    data_dir = config['data']['raw_data_dir']

    test_transform = get_test_augmentation(config['augmentation'])

    test_dataset = CervicalSpineDataset(
        data_dir=data_dir,
        annotations_file=annotations_file,
        transform=test_transform,
        target_size=tuple(config['data']['target_size']),
        is_training=False
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=True
    )

    print(f"Test samples: {len(test_dataset)}")

    # Evaluate
    predictions, labels, metrics, metadata = evaluate_model(
        model,
        test_loader,
        device,
        threshold=config['evaluation']['decision_threshold'],
        optimize_threshold=config['evaluation'].get('threshold_optimization', True)
    )

    # Print metrics
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"\nThreshold: {metrics['threshold']:.3f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Sensitivity: {metrics['sensitivity']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print(f"PPV: {metrics['ppv']:.4f}")
    print(f"NPV: {metrics['npv']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"AUC-PR: {metrics['auc_pr']:.4f}")
    print(f"MCC: {metrics['mcc']:.4f}")
    print(f"ECE: {metrics['ece']:.4f}")

    print(f"\nConfusion Matrix:")
    print(f"  TP: {metrics['tp']}, TN: {metrics['tn']}")
    print(f"  FP: {metrics['fp']}, FN: {metrics['fn']}")

    # Print confidence intervals
    if 'confidence_intervals' in metrics:
        print("\nConfidence Intervals (95%):")
        for key, (val, lower, upper) in metrics['confidence_intervals'].items():
            print(f"  {key}: {val:.3f} ({lower:.3f} - {upper:.3f})")

    # Save metrics
    metrics_file = output_dir / 'metrics.json'
    with open(metrics_file, 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        metrics_json = {
            k: float(v) if isinstance(v, (np.floating, np.integer)) else v
            for k, v in metrics.items()
            if k != 'confidence_intervals'
        }
        json.dump(metrics_json, f, indent=2)
    print(f"\nMetrics saved to {metrics_file}")

    # Save predictions
    predictions_file = output_dir / 'predictions.npz'
    np.savez(predictions_file, predictions=predictions, labels=labels)
    print(f"Predictions saved to {predictions_file}")

    # Generate visualizations
    if config['evaluation'].get('generate_plots', True):
        print("\nGenerating visualizations...")

        # ROC curve
        plot_roc_curve(
            labels,
            predictions,
            save_path=output_dir / 'roc_curve.png'
        )

        # PR curve
        plot_precision_recall_curve(
            labels,
            predictions,
            save_path=output_dir / 'pr_curve.png'
        )

        # Confusion matrix
        plot_confusion_matrix(
            labels,
            predictions,
            threshold=metrics['threshold'],
            save_path=output_dir / 'confusion_matrix.png'
        )

        # Calibration curve
        plot_calibration_curve(
            labels,
            predictions,
            save_path=output_dir / 'calibration_curve.png'
        )

        print(f"Visualizations saved to {output_dir}")

    # Generate report
    report_file = output_dir / 'evaluation_report.txt'
    with open(report_file, 'w') as f:
        f.write("POST-ACDF INFECTION DETECTION MODEL - EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Test Dataset: {annotations_file}\n")
        f.write(f"Number of Samples: {len(test_dataset)}\n\n")

        f.write("METRICS\n")
        f.write("-" * 60 + "\n")
        f.write(f"Threshold: {metrics['threshold']:.3f}\n")
        f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"Sensitivity (Recall): {metrics['sensitivity']:.4f}\n")
        f.write(f"Specificity: {metrics['specificity']:.4f}\n")
        f.write(f"Positive Predictive Value (PPV): {metrics['ppv']:.4f}\n")
        f.write(f"Negative Predictive Value (NPV): {metrics['npv']:.4f}\n")
        f.write(f"F1 Score: {metrics['f1_score']:.4f}\n")
        f.write(f"AUC-ROC: {metrics['auc_roc']:.4f}\n")
        f.write(f"AUC-PR: {metrics['auc_pr']:.4f}\n")
        f.write(f"Matthews Correlation Coefficient: {metrics['mcc']:.4f}\n")
        f.write(f"Expected Calibration Error: {metrics['ece']:.4f}\n\n")

        f.write("CONFUSION MATRIX\n")
        f.write("-" * 60 + "\n")
        f.write(f"True Positives: {metrics['tp']}\n")
        f.write(f"True Negatives: {metrics['tn']}\n")
        f.write(f"False Positives: {metrics['fp']}\n")
        f.write(f"False Negatives: {metrics['fn']}\n")

    print(f"\nEvaluation report saved to {report_file}")
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
