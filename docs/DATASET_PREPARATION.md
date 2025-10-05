# Dataset Preparation Guide

This guide explains how to prepare your custom dataset for the Post-ACDF Infection Detection Model.

## 📋 Table of Contents

1. [Data Collection](#data-collection)
2. [Image Format Requirements](#image-format-requirements)
3. [Annotation Format](#annotation-format)
4. [Data Organization](#data-organization)
5. [Quality Control](#quality-control)
6. [Privacy and Compliance](#privacy-and-compliance)

---

## 1. Data Collection

### Required Images
- **Type**: Lateral cervical spine X-rays
- **Timing**: Post-ACDF surgery (various time points)
- **Quality**: Clear visualization of pre-vertebral soft tissue
- **Projection**: Lateral view only

### Recommended Sample Size
- **Minimum**: 200 images (100 per class for binary classification)
- **Recommended**: 500-1000 images for robust training
- **Ideal**: 2000+ images for optimal performance

### Class Distribution
- Aim for balanced dataset if possible
- If imbalanced, ensure at least 20-30% minority class
- The model includes class balancing techniques for imbalanced data

---

## 2. Image Format Requirements

### Supported Formats
- **DICOM** (.dcm, .dicom) - Preferred for medical imaging
- **PNG** (.png) - Lossless compression
- **JPEG** (.jpg, .jpeg) - Acceptable but not ideal due to compression

### Image Specifications
- **Resolution**: Minimum 512×512 pixels (higher is better)
- **Bit Depth**: 8-bit or 16-bit grayscale (DICOM preferred)
- **Color Space**: Grayscale or RGB (will be converted)
- **File Size**: No strict limit, but typically 100KB - 5MB

### Image Quality Criteria
✅ **Include:**
- Clear vertebral structures (C2-C7)
- Visible pre-vertebral soft tissue
- Adequate contrast
- Minimal artifacts

❌ **Exclude:**
- Severely rotated or oblique views
- Excessive motion blur
- Corrupted or incomplete images
- Images with patient identifying information visible

---

## 3. Annotation Format

### CSV File Structure

Create a CSV file `data/annotations/labels.csv` with the following columns:

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `image_id` | String | Unique identifier | "IMG_001" |
| `image_path` | String | Relative path from data/raw/ | "patient001.png" |
| `infection_status` | Integer | 0 = no infection, 1 = infection | 1 |
| `post_op_day` | Integer | Days post-surgery | 7 |
| `patient_id` | String | De-identified patient ID | "P001" |
| `vertebrae_level` | String (optional) | Primary ACDF level | "C5-C6" |
| `diabetes` | Integer (optional) | 0 = no, 1 = yes | 0 |
| `smoking` | Integer (optional) | 0 = no, 1 = yes | 1 |

### Example CSV

```csv
image_id,image_path,infection_status,post_op_day,patient_id,vertebrae_level
IMG_001,xrays/patient001_day3.png,0,3,P001,C5-C6
IMG_002,xrays/patient002_day7.dcm,1,7,P002,C4-C5
IMG_003,xrays/patient003_day14.png,0,14,P003,C6-C7
IMG_004,xrays/patient004_day1.png,1,1,P004,C5-C6
```

### Annotation Guidelines

1. **Infection Status**:
   - Use clinical diagnosis as ground truth
   - Include lab confirmation (CRP, ESR) when available
   - Consider both superficial and deep infections
   - Document infection onset timing

2. **Temporal Data**:
   - Record exact post-operative day
   - Include multiple time points per patient if available
   - Note: Ensure temporal independence in train/test splits

3. **Additional Metadata**:
   - Risk factors (diabetes, smoking, obesity)
   - Surgical details (levels fused, hardware used)
   - Clinical outcomes

---

## 4. Data Organization

### Directory Structure

```
data/
├── raw/                          # Original images
│   ├── xrays/
│   │   ├── patient001_day3.png
│   │   ├── patient002_day7.dcm
│   │   └── ...
│   └── README.txt               # Data source documentation
├── processed/                   # Preprocessed images (auto-generated)
└── annotations/
    ├── labels.csv              # Main annotations
    ├── train_split.csv         # Training set (auto-generated)
    ├── val_split.csv          # Validation set (auto-generated)
    └── test_split.csv         # Test set (auto-generated)
```

### File Naming Convention

Recommended naming scheme:
```
{patient_id}_{timepoint}_{view}.{extension}

Examples:
P001_day3_lateral.png
P002_day7_lateral.dcm
```

---

## 5. Quality Control

### Pre-Processing Checklist

- [ ] All images are de-identified (no PHI visible)
- [ ] Images are properly oriented (lateral view)
- [ ] Image quality meets minimum standards
- [ ] Annotations are complete and accurate
- [ ] File paths in CSV match actual file locations
- [ ] No duplicate images
- [ ] Class labels are verified

### Automated Validation

Run the validation script:

```bash
python scripts/validate_dataset.py --annotations data/annotations/labels.csv --data_dir data/raw
```

This will check:
- File existence
- Image readability
- Annotation completeness
- Class distribution
- Image dimensions

### Manual Review

1. **Random Sampling**: Review 10% of images manually
2. **Edge Cases**: Review all borderline infection cases
3. **Quality Check**: Verify image quality standards
4. **Label Verification**: Cross-check with clinical records

---

## 6. Privacy and Compliance

### HIPAA Compliance

✅ **Required Steps**:
1. Remove all Protected Health Information (PHI):
   - Patient names, dates, IDs (use de-identified codes)
   - Remove text annotations from images
   - Strip DICOM metadata containing PHI

2. Obtain proper IRB approval and informed consent

3. Secure data storage:
   - Encrypted storage
   - Access control
   - Audit logging

### De-identification Script

```bash
# Remove DICOM metadata
python scripts/deidentify_dicom.py \
  --input_dir data/raw/dicom/ \
  --output_dir data/raw/deidentified/ \
  --keep_clinical_tags
```

### Data Sharing

If sharing the dataset:
- Ensure all PHI is removed
- Provide data use agreement
- Document de-identification process
- Include IRB approval documentation

---

## 🚀 Quick Start Example

### Step 1: Collect Images

Place your X-ray images in `data/raw/xrays/`

### Step 2: Create Annotations

Create `data/annotations/labels.csv`:

```csv
image_id,image_path,infection_status,post_op_day,patient_id
001,xrays/img001.png,0,3,P001
002,xrays/img002.png,1,7,P002
003,xrays/img003.png,0,14,P003
```

### Step 3: Validate Dataset

```bash
python scripts/validate_dataset.py
```

### Step 4: Create Splits

```bash
python -c "
from src.data.dataloader import create_data_splits
train_df, val_df, test_df = create_data_splits('data/annotations/labels.csv')
"
```

### Step 5: Start Training

```bash
python train.py --config configs/config.yaml
```

---

## 📊 Dataset Statistics

After preparation, your dataset should have:

```
Total Images: X
├── Training: ~70% (Y images)
├── Validation: ~15% (Z images)
└── Test: ~15% (W images)

Class Distribution:
├── No Infection: A (X%)
└── Infection: B (Y%)

Image Characteristics:
├── Format: DICOM/PNG/JPG
├── Size: 512×512 to 2048×2048
└── Bit Depth: 8-16 bit
```

---

## ❓ Troubleshooting

### Common Issues

**Issue**: Images not loading
- **Solution**: Check file paths in CSV, ensure correct relative paths

**Issue**: Class imbalance too severe
- **Solution**: Enable SMOTE or weighted sampling in config

**Issue**: DICOM files not readable
- **Solution**: Ensure pydicom is installed, check DICOM compliance

**Issue**: Poor model performance
- **Solution**: Review image quality, ensure adequate sample size, verify labels

---

## 📞 Support

For dataset preparation questions:
- Check [FAQ.md](FAQ.md)
- Open an issue on GitHub
- Contact: [your-email@domain.com]

---

## ✅ Dataset Readiness Checklist

Before training:
- [ ] All images collected and organized
- [ ] Annotations CSV created and validated
- [ ] Images de-identified (HIPAA compliant)
- [ ] Quality control performed
- [ ] Data splits created
- [ ] No data leakage (patient-level split if multiple images per patient)
- [ ] Backup created
- [ ] Documentation complete
