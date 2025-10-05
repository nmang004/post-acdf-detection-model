# Streamlit Web Interface Guide

User-friendly web interface for the Post-ACDF Infection Detection System.

## 🌟 Overview

The Streamlit web app provides a simple, intuitive interface for clinical users to analyze cervical spine X-rays without using command-line tools.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Make sure all dependencies are installed
pip install -r requirements.txt
```

### 2. Train or Download a Model

You need a trained model checkpoint before running the app:

```bash
# Option 1: Train your own model
python train.py --config configs/config.yaml

# Option 2: Place a pre-trained checkpoint at
# models/saved_models/best_model.pth
```

### 3. Run the Web App

```bash
streamlit run app.py
```

The app will automatically open in your default web browser at `http://localhost:8501`

## 📱 User Interface

### Home Screen

![Streamlit Interface](../screenshots/streamlit_home.png)

The interface includes:

1. **Header** - Application title and description
2. **Sidebar** - Information, instructions, and settings
3. **Upload Section** - Drag-and-drop file uploader
4. **Analysis Section** - Results and visualizations
5. **Download Section** - PDF report generation

### Features

#### 1. Image Upload
- **Supported formats**: PNG, JPG, JPEG, DICOM (.dcm)
- **Drag-and-drop** or click to browse
- **Automatic validation** of file type and format

#### 2. Real-time Analysis
- Click "Analyze X-ray" button
- Processing indicator shows progress
- Results appear in seconds

#### 3. Results Display

**Risk Assessment Card:**
- Color-coded risk level (Green/Yellow/Red)
- Infection probability percentage
- Clear prediction (Infection / No Infection)

**Metrics Dashboard:**
- Infection Probability
- Risk Category
- Uncertainty Estimate

**Visual Analysis:**
- Original X-ray image
- Grad-CAM attention heatmap
- Overlay visualization

#### 4. Clinical Interpretation
- Risk-based recommendations
- Clinical action items
- Evidence-based guidance

#### 5. PDF Report Download
- Professional clinical report
- All metrics and findings
- Downloadable for medical records

## 🎯 Usage Workflow

### For Radiologists/Clinicians

1. **Upload X-ray**
   - Click the upload box
   - Select lateral cervical spine X-ray
   - Verify image loaded correctly

2. **Review Image**
   - Confirm image quality
   - Verify correct patient/study
   - Check image orientation

3. **Analyze**
   - Click "Analyze X-ray" button
   - Wait for processing (5-10 seconds)

4. **Interpret Results**
   - Review infection probability
   - Check risk level
   - Examine Grad-CAM heatmap
   - Read clinical recommendations

5. **Clinical Decision**
   - Correlate with clinical findings
   - Consider patient history
   - Review lab results
   - Make informed decision

6. **Document**
   - Download PDF report
   - Attach to medical records
   - Share with care team if needed

## ⚙️ Settings

Access settings in the sidebar:

### Show Grad-CAM Visualization
- **On** (default): Display attention heatmaps
- **Off**: Show results only (faster)

### Show Uncertainty Estimate
- **On** (default): Display model confidence
- **Off**: Hide uncertainty metrics

## 🔧 Configuration

### Custom Port

```bash
streamlit run app.py --server.port 8080
```

### Custom Host (for network access)

```bash
streamlit run app.py --server.address 0.0.0.0
```

### Disable Auto-open Browser

```bash
streamlit run app.py --server.headless true
```

### Full Configuration

Create `.streamlit/config.toml`:

```toml
[server]
port = 8501
headless = false
address = "localhost"

[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
font = "sans serif"

[browser]
gatherUsageStats = false
```

## 🌐 Deployment Options

### Option 1: Local Network (Hospital Internal)

```bash
# Run on local network
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Access from other computers:
```
http://<your-ip-address>:8501
```

### Option 2: Streamlit Cloud (Public/Demo)

1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Deploy your app
4. Get shareable URL

**Note**: Only use for demo/non-PHI data!

### Option 3: Docker Container

Create `Dockerfile`:

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
```

Build and run:

```bash
docker build -t acdf-detection .
docker run -p 8501:8501 acdf-detection
```

### Option 4: Production Server (with authentication)

For production deployment with security:

```python
# Add to app.py
import streamlit_authenticator as stauth

# Configure authentication
authenticator = stauth.Authenticate(
    credentials,
    'acdf_detection',
    'auth_key',
    cookie_expiry_days=30
)

name, authentication_status, username = authenticator.login('Login', 'main')

if authentication_status:
    # Show app
    main()
elif authentication_status == False:
    st.error('Username/password is incorrect')
```

## 📊 Performance Optimization

### For Faster Loading

1. **Model Caching**: Models are cached automatically with `@st.cache_resource`

2. **Image Processing**: Optimized for speed
   - Automatic resizing
   - Efficient preprocessing

3. **Batch Processing**: Process multiple images efficiently

### For Large Datasets

```python
# In app.py, adjust batch processing
MAX_UPLOAD_SIZE = 10  # MB
st.file_uploader(..., max_file_size=MAX_UPLOAD_SIZE)
```

## 🔒 Security Considerations

### HIPAA Compliance

**For Clinical Use:**

1. **Data Handling**
   - Don't store uploaded images permanently
   - Clear temporary files immediately
   - No logging of PHI

2. **Network Security**
   - Use HTTPS (SSL/TLS)
   - VPN or hospital network only
   - Authentication required

3. **Access Control**
   - User authentication
   - Role-based access
   - Audit logging

### Implementation

```python
# Add to app.py
import os
from datetime import datetime

# Audit logging
def log_access(username, action):
    with open('audit_log.txt', 'a') as f:
        f.write(f"{datetime.now()},{username},{action}\n")

# Secure file cleanup
def secure_delete(filepath):
    if os.path.exists(filepath):
        os.remove(filepath)
        log_access(username, f"deleted {filepath}")
```

## 🐛 Troubleshooting

### Issue: "Model not found"

**Solution:**
```bash
# Train a model first
python train.py --config configs/config.yaml

# Or place checkpoint at correct location
cp your_model.pth models/saved_models/best_model.pth
```

### Issue: "CUDA out of memory"

**Solution:**
```python
# In app.py, force CPU mode
device = 'cpu'  # Change from 'cuda'
```

Or increase GPU memory:
```bash
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

### Issue: Upload fails

**Solution:**
```bash
# Increase max upload size in .streamlit/config.toml
[server]
maxUploadSize = 200  # MB
```

### Issue: Slow performance

**Solutions:**

1. Use CPU for inference if GPU is slow
2. Reduce image size in preprocessing
3. Disable Grad-CAM for faster results
4. Use model quantization

## 📈 Usage Analytics (Optional)

Track usage with Google Analytics or custom logging:

```python
# Add to app.py
import streamlit.components.v1 as components

# Google Analytics
components.html("""
<script async src="https://www.googletagmanager.com/gtag/js?id=GA_ID"></script>
<script>
  window.dataLayer = window.dataLayer || [];
  function gtag(){dataLayer.push(arguments);}
  gtag('js', new Date());
  gtag('config', 'GA_ID');
</script>
""", height=0)
```

## 🎨 Customization

### Change Theme

Create `.streamlit/config.toml`:

```toml
[theme]
primaryColor = "#FF4B4B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"
```

### Add Logo

```python
# In app.py
st.sidebar.image("logo.png", use_container_width=True)
```

### Custom CSS

```python
# In app.py
st.markdown("""
<style>
    .custom-class {
        /* Your custom styles */
    }
</style>
""", unsafe_allow_html=True)
```

## 📞 Support

### For Technical Issues
- Check logs: `~/.streamlit/logs/`
- Debug mode: `streamlit run app.py --logger.level=debug`
- Community: [Streamlit Forum](https://discuss.streamlit.io)

### For Clinical Questions
- Consult documentation
- Contact development team
- Review clinical validation studies

## ✅ Pre-deployment Checklist

Before deploying to production:

- [ ] Model trained and validated
- [ ] HIPAA compliance verified
- [ ] Authentication implemented
- [ ] HTTPS/SSL configured
- [ ] Access control established
- [ ] Audit logging enabled
- [ ] PHI handling procedures documented
- [ ] User training completed
- [ ] Backup procedures in place
- [ ] Disaster recovery plan ready
- [ ] Clinical validation completed
- [ ] IRB approval obtained (if required)

## 🚀 Going Live

### Step 1: Final Testing
```bash
# Test locally
streamlit run app.py

# Test all features
# Upload various image types
# Verify all results
# Check PDF generation
```

### Step 2: Deploy
```bash
# For internal network
streamlit run app.py --server.address 0.0.0.0

# For cloud (with proper security)
# Deploy to cloud provider with HIPAA compliance
```

### Step 3: Monitor
```bash
# Check logs regularly
tail -f ~/.streamlit/logs/streamlit.log

# Monitor performance
# Track usage analytics
# Review error rates
```

## 📚 Additional Resources

- [Streamlit Documentation](https://docs.streamlit.io)
- [Streamlit Gallery](https://streamlit.io/gallery)
- [Deployment Guide](https://docs.streamlit.io/deploy)
- [HIPAA Guidelines for AI](https://www.hhs.gov/hipaa/)

---

**Need Help?**
- Documentation: See [README.md](../README.md)
- Issues: GitHub Issues
- Email: [your-email@domain.com]
