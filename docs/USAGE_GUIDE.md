# Usage Guide

Complete guide for using the Post-ACDF Infection Detection Model.

## 📋 Table of Contents

1. [Installation](#installation)
2. [Configuration](#configuration)
3. [Training](#training)
4. [Evaluation](#evaluation)
5. [Inference](#inference)
6. [Advanced Usage](#advanced-usage)
7. [Troubleshooting](#troubleshooting)

---

## 1. Installation

### Prerequisites

- Python 3.8 or higher
- CUDA 11.0+ (for GPU training)
- 8GB+ RAM (16GB+ recommended)
- 10GB+ free disk space

### Step 1: Clone Repository

```bash
git clone <repository-url>
cd post-acdf-detection-model
```

### Step 2: Create Virtual Environment

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n acdf python=3.9
conda activate acdf
```

### Step 3: Install Dependencies

```bash
# Install PyTorch (select appropriate CUDA version)
# For CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CPU only:
pip install torch torchvision

# Install other dependencies
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

---

## 2. Configuration

### Understanding config.yaml

The configuration file controls all aspects of the pipeline:

```yaml
# Key sections
project:           # Project metadata
data:             # Data paths and processing
preprocessing:    # Image preprocessing
augmentation:     # Data augmentation
model:            # Model architecture
training:         # Training hyperparameters
evaluation:       # Evaluation settings
inference:        # Inference settings
```

### Common Configuration Changes

#### Change Model Architecture

```yaml
model:
  architecture: "resnet50"  # Options: resnet50, densenet121, efficientnet-b0
  pretrained: true
```

#### Adjust Training Parameters

```yaml
training:
  batch_size: 16          # Reduce if out of memory
  num_epochs: 100
  learning_rate: 0.0001
```

#### Handle Class Imbalance

```yaml
data:
  balance_method: "weighted"  # Options: weighted, oversample, smote
  positive_class_weight: 3.0

training:
  loss:
    name: "focal_loss"    # Options: focal_loss, weighted_bce, binary_cross_entropy
    focal_gamma: 2.0
```

---

## 3. Training

### Basic Training

```bash
python train.py --config configs/config.yaml
```

### Training with Custom Data

```bash
python train.py \
  --config configs/config.yaml \
  --data_dir /path/to/images \
  --annotations /path/to/labels.csv
```

### Cross-Validation Training

Train on specific fold:
```bash
python train.py --config configs/config.yaml --fold 0
```

Train all folds:
```bash
for fold in {0..4}; do
  python train.py --config configs/config.yaml --fold $fold
done
```

### Resume Training

```bash
python train.py \
  --config configs/config.yaml \
  --resume models/saved_models/last_model.pth
```

### Monitor Training

#### TensorBoard
```bash
tensorboard --logdir logs/tensorboard
```
Then open http://localhost:6006

#### Training Logs
```bash
tail -f logs/training.log
```

### Training Output

Training produces:
- `models/saved_models/best_model.pth` - Best model checkpoint
- `models/saved_models/last_model.pth` - Latest checkpoint
- `results/training_history.json` - Training metrics
- `logs/tensorboard/` - TensorBoard logs

---

## 4. Evaluation

### Evaluate Best Model

```bash
python evaluate.py \
  --config configs/config.yaml \
  --checkpoint models/saved_models/best_model.pth \
  --annotations data/annotations/test_split.csv
```

### Custom Output Directory

```bash
python evaluate.py \
  --config configs/config.yaml \
  --checkpoint models/saved_models/best_model.pth \
  --output_dir results/evaluation_fold0
```

### Evaluation Output

The evaluation produces:

1. **Metrics** (`results/evaluation/metrics.json`):
```json
{
  "accuracy": 0.85,
  "sensitivity": 0.82,
  "specificity": 0.88,
  "auc_roc": 0.90,
  "threshold": 0.48
}
```

2. **Visualizations**:
   - `roc_curve.png` - ROC curve
   - `pr_curve.png` - Precision-Recall curve
   - `confusion_matrix.png` - Confusion matrix
   - `calibration_curve.png` - Calibration plot

3. **Report** (`evaluation_report.txt`):
   - Complete metrics summary
   - Confidence intervals
   - Confusion matrix

---

## 5. Inference

### Single Image Prediction

```bash
python predict.py \
  --config configs/config.yaml \
  --checkpoint models/saved_models/best_model.pth \
  --image path/to/xray.png
```

Output:
```
Infection Probability: 72.3%
Risk Level: HIGH
Prediction: Infection
```

### With Grad-CAM Visualization

```bash
python predict.py \
  --config configs/config.yaml \
  --checkpoint models/saved_models/best_model.pth \
  --image path/to/xray.png \
  --gradcam
```

Generates: `results/predictions/xray_gradcam.png`

### With Clinical Report

```bash
python predict.py \
  --config configs/config.yaml \
  --checkpoint models/saved_models/best_model.pth \
  --image path/to/xray.png \
  --save_report
```

Generates: `results/predictions/xray_report.pdf`

### Batch Prediction

```bash
python predict.py \
  --config configs/config.yaml \
  --checkpoint models/saved_models/best_model.pth \
  --image path/to/image_directory/
```

Output: `results/predictions/batch_predictions.json`

### Uncertainty Estimation

```bash
python predict.py \
  --config configs/config.yaml \
  --checkpoint models/saved_models/best_model.pth \
  --image path/to/xray.png \
  --uncertainty
```

---

## 6. Advanced Usage

### Custom Model Architecture

Modify `src/models/base_model.py` to add custom architectures:

```python
def _build_backbone(self):
    if self.architecture == 'custom':
        # Your custom architecture
        backbone = YourCustomModel()
        feature_dim = 2048
        return backbone, feature_dim
```

### Custom Loss Function

Add to `src/training/losses.py`:

```python
class CustomLoss(nn.Module):
    def forward(self, pred, target):
        # Your custom loss
        return loss
```

### Multi-Task Learning

Enable in config:
```yaml
model:
  use_multi_task: true
```

### Ensemble Prediction

```python
from src.inference.predict import EnsemblePredictor

models = [load_model(ckpt) for ckpt in checkpoints]
ensemble = EnsemblePredictor(models, config)
result = ensemble.predict_single(image_path)
```

### Test-Time Augmentation (TTA)

```python
from src.data.augmentation import get_tta_augmentation

tta_transforms = get_tta_augmentation()
predictions = []

for transform in tta_transforms:
    pred = predict_with_transform(image, transform)
    predictions.append(pred)

final_pred = np.mean(predictions)
```

---

## 7. Troubleshooting

### Out of Memory (OOM)

**Solution 1**: Reduce batch size
```yaml
training:
  batch_size: 8  # Reduce from 16
```

**Solution 2**: Enable mixed precision
```yaml
training:
  mixed_precision: true
```

**Solution 3**: Use gradient accumulation
```python
# In trainer.py
accumulation_steps = 2
if (batch_idx + 1) % accumulation_steps == 0:
    optimizer.step()
    optimizer.zero_grad()
```

### Poor Performance

**Check 1**: Verify data quality
```bash
python scripts/validate_dataset.py
```

**Check 2**: Adjust class weights
```yaml
training:
  loss:
    positive_class_weight: 5.0  # Increase for minority class
```

**Check 3**: Try different architecture
```yaml
model:
  architecture: "efficientnet-b3"  # More powerful model
```

### Slow Training

**Solution 1**: Use fewer workers
```yaml
training:
  num_workers: 2  # Reduce from 4
```

**Solution 2**: Enable pin_memory
```yaml
training:
  pin_memory: true
```

**Solution 3**: Use smaller image size
```yaml
data:
  target_size: [384, 384]  # Reduce from [512, 512]
```

### Model Not Converging

**Solution 1**: Adjust learning rate
```yaml
training:
  optimizer:
    learning_rate: 0.00001  # Reduce LR
```

**Solution 2**: Use learning rate scheduling
```yaml
training:
  lr_scheduler:
    enabled: true
    name: "reduce_on_plateau"
```

**Solution 3**: Increase regularization
```yaml
model:
  dropout_rate: 0.6  # Increase from 0.5

training:
  optimizer:
    weight_decay: 0.001  # Increase from 0.0001
```

---

## 📊 Performance Optimization

### GPU Utilization

```bash
# Monitor GPU usage
watch -n 1 nvidia-smi

# Profile training
python train.py --config configs/config.yaml --profile
```

### Data Loading Optimization

```yaml
training:
  num_workers: 4        # Adjust based on CPU cores
  pin_memory: true      # Faster GPU transfer
  prefetch_factor: 2    # Prefetch batches
```

### Model Optimization

```python
# Export to TorchScript for faster inference
model_scripted = torch.jit.script(model)
model_scripted.save('model_scripted.pt')

# Use half precision
model.half()
```

---

## 🔄 Workflow Examples

### Full Training Pipeline

```bash
# 1. Validate dataset
python scripts/validate_dataset.py

# 2. Train model
python train.py --config configs/config.yaml

# 3. Evaluate
python evaluate.py \
  --checkpoint models/saved_models/best_model.pth

# 4. Test on new image
python predict.py \
  --checkpoint models/saved_models/best_model.pth \
  --image new_xray.png \
  --gradcam \
  --save_report
```

### Cross-Validation Pipeline

```bash
# Train all folds
for fold in {0..4}; do
  python train.py --config configs/config.yaml --fold $fold
done

# Evaluate each fold
for fold in {0..4}; do
  python evaluate.py \
    --checkpoint models/saved_models/best_model_fold${fold}.pth \
    --output_dir results/fold${fold}
done

# Aggregate results
python scripts/aggregate_cv_results.py
```

---

## 📞 Support

- **Documentation**: Check [README.md](../README.md)
- **Issues**: Open issue on GitHub
- **Email**: [your-email@domain.com]

---

## ✅ Quick Reference

### Training
```bash
python train.py --config configs/config.yaml [--fold 0] [--resume checkpoint.pth]
```

### Evaluation
```bash
python evaluate.py --checkpoint best_model.pth --annotations test.csv
```

### Prediction
```bash
python predict.py --checkpoint best_model.pth --image xray.png [--gradcam] [--save_report]
```

### Monitoring
```bash
tensorboard --logdir logs/tensorboard
```
