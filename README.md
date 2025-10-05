# Post-ACDF Infection Detection Model

A deep learning-based computer vision system for detecting changes in pre-vertebral soft tissue density on lateral cervical spine X-rays in patients following anterior cervical discectomy and fusion (ACDF) surgery, and predicting post-operative infection risk.

## 🎯 Overview

This project implements a comprehensive machine learning pipeline that:
- Analyzes lateral cervical spine X-ray images
- Detects pre-vertebral soft tissue density changes
- Predicts post-operative infection probability
- Provides interpretable visualizations using Grad-CAM
- Generates clinical risk assessment reports

## 📋 Features

- **Multiple Model Architectures**: ResNet, DenseNet, EfficientNet with transfer learning
- **Advanced Preprocessing**: CLAHE, windowing, denoising for X-ray enhancement
- **ROI Detection**: Automated pre-vertebral soft tissue localization
- **Class Imbalance Handling**: Focal Loss, weighted BCE, SMOTE
- **Comprehensive Metrics**: Sensitivity, Specificity, AUC-ROC, AUC-PR, calibration
- **Uncertainty Estimation**: MC Dropout for prediction confidence
- **Interpretability**: Grad-CAM heatmaps and attention visualization
- **Clinical Reports**: PDF report generation with risk stratification

## 🚀 Quick Start

### Option 1: Web Interface (Recommended for Clinical Use)

Launch the user-friendly Streamlit web app:

```bash
# Install dependencies
pip install -r requirements.txt

# Run web interface
streamlit run app.py
```

Then open your browser to `http://localhost:8501` and:
1. Upload a cervical spine X-ray
2. Click "Analyze X-ray"
3. Review results with Grad-CAM visualization
4. Download PDF clinical report

See [STREAMLIT_GUIDE.md](docs/STREAMLIT_GUIDE.md) for detailed instructions.

### Option 2: Command Line Interface

```bash
# Clone the repository
git clone <repository-url>
cd post-acdf-detection-model

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dataset Preparation

1. Organize your X-ray images:
```
data/raw/
├── patient001_xray.png
├── patient002_xray.dcm
└── ...
```

2. Create annotations CSV file with columns:
   - `image_id`: Unique identifier
   - `image_path`: Relative path to image
   - `infection_status`: 0 (no infection) or 1 (infection)
   - `post_op_day`: Days post-operation
   - `patient_id`: Patient identifier

Example `data/annotations/labels.csv`:
```csv
image_id,image_path,infection_status,post_op_day,patient_id
001,patient001_xray.png,0,3,P001
002,patient002_xray.png,1,7,P002
```

See [DATASET_PREPARATION.md](docs/DATASET_PREPARATION.md) for detailed instructions.

### Training

```bash
# Train with default configuration
python train.py --config configs/config.yaml

# Train with specific fold for cross-validation
python train.py --config configs/config.yaml --fold 0

# Resume training from checkpoint
python train.py --config configs/config.yaml --resume models/saved_models/last_model.pth
```

### Evaluation

```bash
# Evaluate on test set
python evaluate.py \
  --config configs/config.yaml \
  --checkpoint models/saved_models/best_model.pth \
  --annotations data/annotations/test_split.csv
```

### Prediction

```bash
# Single image prediction
python predict.py \
  --config configs/config.yaml \
  --checkpoint models/saved_models/best_model.pth \
  --image path/to/xray.png \
  --gradcam \
  --save_report

# Batch prediction
python predict.py \
  --config configs/config.yaml \
  --checkpoint models/saved_models/best_model.pth \
  --image path/to/image_directory/
```

## 📁 Project Structure

```
post-acdf-detection-model/
├── configs/
│   └── config.yaml              # Configuration file
├── data/
│   ├── raw/                     # Raw X-ray images
│   ├── processed/               # Preprocessed images
│   └── annotations/             # Labels and metadata
├── models/
│   ├── saved_models/           # Trained checkpoints
│   └── architectures/          # Custom architectures
├── src/
│   ├── data/                   # Data processing
│   │   ├── dataloader.py
│   │   ├── preprocessing.py
│   │   └── augmentation.py
│   ├── models/                 # Model definitions
│   │   ├── base_model.py
│   │   └── roi_detector.py
│   ├── training/               # Training pipeline
│   │   ├── trainer.py
│   │   └── losses.py
│   ├── evaluation/             # Evaluation metrics
│   │   ├── metrics.py
│   │   └── visualization.py
│   └── inference/              # Inference pipeline
│       └── predict.py
├── notebooks/                  # Jupyter notebooks
├── train.py                    # Main training script
├── evaluate.py                 # Evaluation script
├── predict.py                  # Prediction script
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## 🔧 Configuration

The `configs/config.yaml` file contains all hyperparameters and settings:

- **Model**: Architecture, pretrained weights, attention mechanisms
- **Data**: Image size, normalization, augmentation
- **Training**: Batch size, epochs, optimizer, learning rate
- **Loss**: Focal loss, weighted BCE, class weights
- **Evaluation**: Metrics, threshold optimization
- **Inference**: Uncertainty estimation, risk levels

## 📊 Model Architecture

### Base Model
- **Backbone**: ResNet50/DenseNet121/EfficientNet (transfer learning)
- **Attention Module**: Channel and spatial attention
- **Classifier Head**: Fully connected layers with dropout
- **Output**: Sigmoid activation for infection probability

### ROI Detector (Optional)
- Faster R-CNN or U-Net for pre-vertebral soft tissue localization
- Automatic ROI extraction and feature extraction

## 📈 Performance Metrics

The model is evaluated using clinical metrics:
- **Sensitivity (Recall)**: Detection of actual infections
- **Specificity**: Correct identification of non-infections
- **AUC-ROC**: Overall discriminative performance
- **AUC-PR**: Performance on imbalanced data
- **Calibration**: Reliability of predicted probabilities

## 🔬 Clinical Usage

### Risk Stratification
- **Low Risk** (0-30%): Routine monitoring
- **Medium Risk** (30-70%): Enhanced monitoring
- **High Risk** (70-100%): Immediate clinical evaluation

### Interpretability
- Grad-CAM heatmaps highlight suspicious regions
- Uncertainty estimates indicate prediction confidence
- PDF reports provide clinical decision support

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@software{post_acdf_detection,
  title = {Post-ACDF Infection Detection Model},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/post-acdf-detection-model}
}
```

## ⚠️ Disclaimer

This model is for research purposes only and should not be used as the sole basis for clinical decisions. All predictions should be reviewed by qualified healthcare professionals in conjunction with comprehensive patient evaluation.

## 📄 License

[Specify your license here]

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact [your email].

## 🙏 Acknowledgments

- Transfer learning models from torchvision and EfficientNet-PyTorch
- Medical imaging preprocessing techniques from MONAI
- Evaluation metrics from scikit-learn

## 📚 References

1. Focal Loss for Dense Object Detection (Lin et al., 2017)
2. Grad-CAM: Visual Explanations from Deep Networks (Selvaraju et al., 2017)
3. Deep Learning for Medical Image Analysis (various sources)

---

**Note**: Always ensure HIPAA compliance and proper de-identification of medical data before use.
