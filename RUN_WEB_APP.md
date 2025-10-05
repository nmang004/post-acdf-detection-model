# 🌐 Run Web Interface

Quick guide to launch the Streamlit web interface.

## One-Command Start

```bash
streamlit run app.py
```

That's it! The app will open in your browser at `http://localhost:8501`

## First Time Setup

```bash
# 1. Install dependencies (first time only)
pip install -r requirements.txt

# 2. Make sure you have a trained model at:
#    models/saved_models/best_model.pth

# 3. Run the app
streamlit run app.py
```

## Usage

1. **Upload X-ray** - Drag and drop or click to browse
2. **Click "Analyze X-ray"** - Wait 5-10 seconds
3. **Review Results** - See probability, risk level, and heatmap
4. **Download Report** - Optional PDF for medical records

## Features

- ✅ Drag-and-drop file upload
- ✅ Real-time analysis
- ✅ Color-coded risk assessment
- ✅ Grad-CAM attention heatmaps
- ✅ Clinical recommendations
- ✅ Downloadable PDF reports
- ✅ No coding required!

## Supported Files

- PNG, JPG, JPEG images
- DICOM files (.dcm)

## Troubleshooting

**"Model not found"**
```bash
# Train a model first
python train.py --config configs/config.yaml
```

**Port already in use**
```bash
# Use different port
streamlit run app.py --server.port 8080
```

**Want network access?**
```bash
# Allow access from other computers
streamlit run app.py --server.address 0.0.0.0
```

## For Clinical Users

This interface is designed for:
- Radiologists
- Surgeons
- Clinical staff
- Anyone who needs to analyze X-rays without coding

**No programming knowledge required!**

## Full Documentation

See [STREAMLIT_GUIDE.md](docs/STREAMLIT_GUIDE.md) for:
- Detailed features
- Deployment options
- Security considerations
- HIPAA compliance
- Customization

## Quick Demo

1. Create sample data:
```bash
python scripts/create_sample_annotations.py
```

2. Run the app:
```bash
streamlit run app.py
```

3. Upload a test X-ray and analyze!

---

**Need Help?**
- Documentation: [README.md](README.md)
- Streamlit Guide: [docs/STREAMLIT_GUIDE.md](docs/STREAMLIT_GUIDE.md)
- Issues: GitHub Issues
