# Quick Start Guide

Get started with the Post-ACDF Infection Detection Model in 5 minutes!

## 🌐 Quick Start: Web Interface (Easiest!)

**For clinical users who want a simple point-and-click interface:**

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run web app
streamlit run app.py

# OR use the launcher script:
# Linux/Mac: ./run_app.sh
# Windows: run_app.bat
```

Open `http://localhost:8501` in your browser and you're ready to analyze X-rays!

See [RUN_WEB_APP.md](RUN_WEB_APP.md) for detailed web interface instructions.

---

## 💻 Alternative: Command Line Interface

For researchers and developers who prefer command-line tools:

## ⚡ Quick Setup

### 1. Install Dependencies (2 minutes)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install PyTorch (choose your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt
```

### 2. Prepare Sample Data (1 minute)

```bash
# Create sample annotations file
python scripts/create_sample_annotations.py

# Validate the sample (will show warnings since images don't exist yet)
python scripts/validate_dataset.py --annotations data/annotations/sample_labels.csv
```

### 3. Add Your Data (Replace samples with real data)

```bash
# Place your X-ray images in:
data/raw/xrays/

# Create your annotations file:
# Edit data/annotations/labels.csv with your data
# Format: image_id, image_path, infection_status, post_op_day, patient_id
```

Example `labels.csv`:
```csv
image_id,image_path,infection_status,post_op_day,patient_id
001,xrays/patient001.png,0,3,P001
002,xrays/patient002.dcm,1,7,P002
```

### 4. Train Model (20-60 minutes depending on dataset size)

```bash
# Start training
python train.py --config configs/config.yaml

# Monitor with TensorBoard
tensorboard --logdir logs/tensorboard
```

### 5. Evaluate & Predict

```bash
# Evaluate on test set
python evaluate.py \
  --checkpoint models/saved_models/best_model.pth \
  --annotations data/annotations/test_split.csv

# Predict on new image
python predict.py \
  --checkpoint models/saved_models/best_model.pth \
  --image path/to/xray.png \
  --gradcam \
  --save_report
```

## 🎯 Common Use Cases

### Use Case 1: Train on Your Dataset

```bash
# 1. Prepare your data
python scripts/validate_dataset.py --annotations data/annotations/labels.csv

# 2. Train with default settings
python train.py --config configs/config.yaml

# 3. Evaluate
python evaluate.py --checkpoint models/saved_models/best_model.pth
```

### Use Case 2: Cross-Validation

```bash
# Train all 5 folds
for fold in {0..4}; do
  python train.py --config configs/config.yaml --fold $fold
done

# Evaluate each fold
for fold in {0..4}; do
  python evaluate.py \
    --checkpoint models/saved_models/best_model_fold${fold}.pth \
    --output_dir results/fold${fold}
done
```

### Use Case 3: Inference on New Images

```bash
# Single image with visualization
python predict.py \
  --checkpoint models/saved_models/best_model.pth \
  --image new_xray.png \
  --gradcam \
  --save_report

# Batch prediction
python predict.py \
  --checkpoint models/saved_models/best_model.pth \
  --image /path/to/images/
```

## 📊 Expected Results

After training, you should see:

**Training Output:**
- `models/saved_models/best_model.pth` - Best checkpoint
- `logs/tensorboard/` - Training curves
- `results/training_history.json` - Metrics history

**Evaluation Output:**
- ROC curve (AUC typically 0.80-0.95 on good datasets)
- Precision-Recall curve
- Confusion matrix
- Calibration plot
- Detailed metrics report

**Prediction Output:**
- Infection probability (0-100%)
- Risk level (Low/Medium/High)
- Grad-CAM visualization
- Clinical PDF report

## 🔧 Troubleshooting

### Problem: Out of memory during training

**Solution:**
```yaml
# In configs/config.yaml
training:
  batch_size: 8  # Reduce from 16
  mixed_precision: true  # Enable if not already
```

### Problem: Poor performance (AUC < 0.70)

**Solutions:**
1. Check data quality: `python scripts/validate_dataset.py`
2. Increase dataset size (aim for 500+ samples)
3. Adjust class weights in config
4. Try different architecture (efficientnet-b3 instead of resnet50)

### Problem: Model not converging

**Solution:**
```yaml
# In configs/config.yaml
training:
  optimizer:
    learning_rate: 0.00001  # Reduce LR
  lr_scheduler:
    enabled: true
    name: "reduce_on_plateau"
```

## 📚 Next Steps

1. **Read Full Documentation**
   - [README.md](README.md) - Complete overview
   - [DATASET_PREPARATION.md](docs/DATASET_PREPARATION.md) - Data guide
   - [USAGE_GUIDE.md](docs/USAGE_GUIDE.md) - Detailed usage

2. **Explore Notebooks**
   - `notebooks/01_getting_started.ipynb` - Interactive tutorial

3. **Customize Model**
   - Modify `configs/config.yaml` for hyperparameters
   - Edit `src/models/base_model.py` for custom architectures
   - Add custom losses in `src/training/losses.py`

## ✅ Checklist

Before deploying your model:

- [ ] Dataset validated (no errors in validation script)
- [ ] Minimum 200 samples (500+ recommended)
- [ ] Class imbalance addressed (weighted loss or resampling)
- [ ] Model trained for sufficient epochs (early stopping triggered)
- [ ] Evaluation metrics meet requirements (AUC > 0.80)
- [ ] Grad-CAM visualizations make clinical sense
- [ ] Model tested on held-out test set
- [ ] All patient data de-identified (HIPAA compliant)
- [ ] Clinical validation performed by experts

## 🚀 Production Deployment

For production use:

1. **Export Model**
```python
import torch
model = torch.jit.script(model)
model.save('model_production.pt')
```

2. **Create API** (example with FastAPI)
```python
# See docs/DEPLOYMENT.md for full code
from fastapi import FastAPI, File
app = FastAPI()

@app.post("/predict")
async def predict(file: bytes = File(...)):
    # Load image, predict, return result
    pass
```

3. **Monitor Performance**
- Track prediction accuracy over time
- Monitor for distribution shift
- Regular model retraining with new data

## 📞 Support

- **Documentation**: Check [docs/](docs/) folder
- **Issues**: GitHub Issues
- **Email**: [your-email@domain.com]

---

**Note**: This model is for research purposes. Clinical decisions should be made by qualified healthcare professionals.
