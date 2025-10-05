"""
Evaluation metrics for infection prediction model.
Includes clinical metrics, ROC curves, and statistical analysis.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix
)
from scipy import stats
from typing import Dict, Tuple, Optional
import torch


def calculate_clinical_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """
    Calculate clinical metrics for infection prediction.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        threshold: Classification threshold

    Returns:
        Dictionary of metrics
    """
    # Binary predictions
    y_pred_binary = (y_pred >= threshold).astype(int)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()

    # Sensitivity (Recall, True Positive Rate)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # Specificity (True Negative Rate)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # Precision (Positive Predictive Value)
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    # Negative Predictive Value
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    # Accuracy
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    # F1 Score
    f1 = 2 * (ppv * sensitivity) / (ppv + sensitivity) if (ppv + sensitivity) > 0 else 0.0

    # Matthews Correlation Coefficient
    mcc_num = (tp * tn) - (fp * fn)
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = mcc_num / mcc_den if mcc_den > 0 else 0.0

    # ROC AUC
    try:
        auc_roc = roc_auc_score(y_true, y_pred)
    except:
        auc_roc = 0.0

    # PR AUC
    try:
        auc_pr = average_precision_score(y_true, y_pred)
    except:
        auc_pr = 0.0

    metrics = {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'ppv': ppv,
        'npv': npv,
        'f1_score': f1,
        'mcc': mcc,
        'auc_roc': auc_roc,
        'auc_pr': auc_pr,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }

    return metrics


def find_optimal_threshold(y_true: np.ndarray, y_pred: np.ndarray, method: str = 'youden') -> float:
    """
    Find optimal classification threshold.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        method: 'youden' (Youden's J statistic) or 'f1' (maximize F1)

    Returns:
        Optimal threshold
    """
    if method == 'youden':
        # Youden's J statistic: maximize (sensitivity + specificity - 1)
        fpr, tpr, thresholds = roc_curve(y_true, y_pred)
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        return thresholds[optimal_idx]

    elif method == 'f1':
        # Maximize F1 score
        thresholds = np.linspace(0, 1, 100)
        f1_scores = []

        for threshold in thresholds:
            y_pred_binary = (y_pred >= threshold).astype(int)
            f1 = f1_score(y_true, y_pred_binary)
            f1_scores.append(f1)

        optimal_idx = np.argmax(f1_scores)
        return thresholds[optimal_idx]

    else:
        raise ValueError(f"Unsupported method: {method}")


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_func,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_state: int = 42
) -> Tuple[float, float, float]:
    """
    Calculate bootstrap confidence interval for a metric.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        metric_func: Function to calculate metric
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level (0-1)
        random_state: Random seed

    Returns:
        (metric_value, lower_ci, upper_ci)
    """
    np.random.seed(random_state)

    n_samples = len(y_true)
    bootstrap_metrics = []

    for _ in range(n_bootstrap):
        # Bootstrap sample
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        y_true_boot = y_true[indices]
        y_pred_boot = y_pred[indices]

        # Calculate metric
        try:
            metric = metric_func(y_true_boot, y_pred_boot)
            bootstrap_metrics.append(metric)
        except:
            continue

    bootstrap_metrics = np.array(bootstrap_metrics)

    # Calculate confidence interval
    alpha = 1 - confidence_level
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100

    lower_ci = np.percentile(bootstrap_metrics, lower_percentile)
    upper_ci = np.percentile(bootstrap_metrics, upper_percentile)

    # Original metric
    metric_value = metric_func(y_true, y_pred)

    return metric_value, lower_ci, upper_ci


def calculate_confidence_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95
) -> Dict[str, Tuple[float, float, float]]:
    """
    Calculate confidence intervals for all metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level

    Returns:
        Dictionary with (value, lower_ci, upper_ci) for each metric
    """
    metrics_ci = {}

    # AUC-ROC
    metrics_ci['auc_roc'] = bootstrap_confidence_interval(
        y_true, y_pred,
        lambda yt, yp: roc_auc_score(yt, yp),
        n_bootstrap, confidence_level
    )

    # AUC-PR
    metrics_ci['auc_pr'] = bootstrap_confidence_interval(
        y_true, y_pred,
        lambda yt, yp: average_precision_score(yt, yp),
        n_bootstrap, confidence_level
    )

    # Sensitivity
    metrics_ci['sensitivity'] = bootstrap_confidence_interval(
        y_true, y_pred,
        lambda yt, yp: recall_score(yt, (yp >= 0.5).astype(int)),
        n_bootstrap, confidence_level
    )

    # Specificity
    def calc_specificity(yt, yp):
        tn, fp, fn, tp = confusion_matrix(yt, (yp >= 0.5).astype(int)).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics_ci['specificity'] = bootstrap_confidence_interval(
        y_true, y_pred,
        calc_specificity,
        n_bootstrap, confidence_level
    )

    return metrics_ci


def calibration_curve(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate calibration curve for predicted probabilities.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        n_bins: Number of bins

    Returns:
        (mean_predicted_prob, fraction_positives)
    """
    from sklearn.calibration import calibration_curve as sk_calibration

    fraction_positives, mean_predicted = sk_calibration(
        y_true, y_pred, n_bins=n_bins, strategy='uniform'
    )

    return mean_predicted, fraction_positives


def expected_calibration_error(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> float:
    """
    Calculate Expected Calibration Error (ECE).

    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        n_bins: Number of bins

    Returns:
        ECE value
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_pred, bin_edges[1:-1])

    ece = 0.0
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() > 0:
            bin_accuracy = y_true[mask].mean()
            bin_confidence = y_pred[mask].mean()
            bin_weight = mask.sum() / len(y_true)
            ece += bin_weight * np.abs(bin_accuracy - bin_confidence)

    return ece


class MetricsCalculator:
    """Unified metrics calculator."""

    def __init__(self, threshold: float = 0.5, optimize_threshold: bool = False):
        """
        Args:
            threshold: Classification threshold
            optimize_threshold: Whether to optimize threshold
        """
        self.threshold = threshold
        self.optimize_threshold = optimize_threshold

    def calculate_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        with_ci: bool = False,
        n_bootstrap: int = 1000
    ) -> Dict:
        """
        Calculate all metrics.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted probabilities
            with_ci: Calculate confidence intervals
            n_bootstrap: Number of bootstrap samples

        Returns:
            Dictionary of all metrics
        """
        # Optimize threshold if requested
        if self.optimize_threshold:
            self.threshold = find_optimal_threshold(y_true, y_pred, method='youden')

        # Clinical metrics
        metrics = calculate_clinical_metrics(y_true, y_pred, self.threshold)

        # Add threshold
        metrics['threshold'] = self.threshold

        # Calibration
        metrics['ece'] = expected_calibration_error(y_true, y_pred)

        # Confidence intervals
        if with_ci:
            metrics_ci = calculate_confidence_intervals(y_true, y_pred, n_bootstrap)
            metrics['confidence_intervals'] = metrics_ci

        return metrics

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Shorthand for calculate_all_metrics."""
        return self.calculate_all_metrics(y_true, y_pred)


if __name__ == "__main__":
    # Test metrics
    np.random.seed(42)

    # Generate dummy data
    n_samples = 100
    y_true = np.random.randint(0, 2, n_samples)
    y_pred = np.random.rand(n_samples)

    # Calculate metrics
    calculator = MetricsCalculator(optimize_threshold=True)
    metrics = calculator.calculate_all_metrics(y_true, y_pred, with_ci=True)

    print("Metrics:")
    for key, value in metrics.items():
        if key != 'confidence_intervals':
            print(f"{key}: {value}")

    print("\nConfidence Intervals:")
    for key, (val, lower, upper) in metrics['confidence_intervals'].items():
        print(f"{key}: {val:.3f} ({lower:.3f} - {upper:.3f})")
