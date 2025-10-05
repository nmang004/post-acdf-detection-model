"""
Streamlit Web Application for Post-ACDF Infection Detection
User-friendly interface for clinical use
"""

import streamlit as st
import torch
import yaml
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from io import BytesIO
import base64

from src.models.base_model import create_model
from src.inference.predict import InfectionPredictor
from src.evaluation.visualization import GradCAM


# Page configuration
st.set_page_config(
    page_title="Post-ACDF Infection Detection",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .risk-low {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 2px solid #28a745;
    }
    .risk-medium {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 2px solid #ffc107;
    }
    .risk-high {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 2px solid #dc3545;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_config():
    """Load model and configuration (cached)."""
    try:
        # Load config
        with open('configs/config.yaml', 'r') as f:
            config = yaml.safe_load(f)

        # Check for checkpoint
        checkpoint_path = 'models/saved_models/best_model.pth'

        if not Path(checkpoint_path).exists():
            st.error(f"⚠️ Model checkpoint not found at {checkpoint_path}")
            st.info("Please train a model first using: `python train.py --config configs/config.yaml`")
            return None, None, None

        # Load model
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = create_model(config['model'])

        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()

        # Create predictor
        predictor = InfectionPredictor(
            model=model,
            config=config,
            device=device,
            uncertainty_estimation=True
        )

        return predictor, config, checkpoint

    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None


def process_uploaded_image(uploaded_file):
    """Process uploaded image file."""
    try:
        # Read image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            st.error("Failed to read image. Please upload a valid image file.")
            return None

        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return image

    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
        return None


def display_prediction_results(result, original_image, heatmap=None):
    """Display prediction results in a structured format."""

    # Risk level styling
    risk_level = result['risk_level']
    prob = result['probability']

    if risk_level == 'low':
        risk_class = 'risk-low'
        risk_color = '#28a745'
        risk_emoji = '✅'
    elif risk_level == 'medium':
        risk_class = 'risk-medium'
        risk_color = '#ffc107'
        risk_emoji = '⚠️'
    else:
        risk_class = 'risk-high'
        risk_color = '#dc3545'
        risk_emoji = '🚨'

    # Results section
    st.markdown("---")
    st.markdown("## 📊 Analysis Results")

    # Main result card
    st.markdown(f"""
    <div class="{risk_class}">
        <h2>{risk_emoji} Risk Level: {risk_level.upper()}</h2>
        <h3>Infection Probability: {prob:.1%}</h3>
        <p><strong>Prediction:</strong> {result['prediction']}</p>
    </div>
    """, unsafe_allow_html=True)

    # Metrics in columns
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Infection Probability",
            value=f"{prob:.1%}",
            delta=None
        )

    with col2:
        st.metric(
            label="Risk Category",
            value=risk_level.upper(),
            delta=None
        )

    with col3:
        if 'uncertainty' in result:
            st.metric(
                label="Uncertainty",
                value=f"{result['uncertainty']:.3f}",
                delta=None,
                help="Lower is better. Indicates model confidence."
            )

    # Visualization
    st.markdown("---")
    st.markdown("## 🔍 Visual Analysis")

    if heatmap is not None:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### Original X-ray")
            st.image(original_image, use_container_width=True)

        with col2:
            st.markdown("### Attention Heatmap")
            fig, ax = plt.subplots(figsize=(8, 8))
            im = ax.imshow(heatmap, cmap='jet')
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046)
            st.pyplot(fig)
            plt.close()

        with col3:
            st.markdown("### Overlay")
            # Create overlay
            if original_image.max() <= 1.0:
                display_image = (original_image * 255).astype(np.uint8)
            else:
                display_image = original_image.astype(np.uint8)

            heatmap_resized = cv2.resize(heatmap, (display_image.shape[1], display_image.shape[0]))
            heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
            overlaid = cv2.addWeighted(display_image, 0.5, heatmap_colored, 0.5, 0)

            st.image(overlaid, use_container_width=True)
    else:
        st.image(original_image, caption="Input X-ray", use_container_width=True)

    # Clinical interpretation
    st.markdown("---")
    st.markdown("## 🏥 Clinical Interpretation")

    if risk_level == 'low':
        interpretation = """
        **Low risk of post-operative infection detected.**

        **Recommendations:**
        - Continue routine post-operative monitoring
        - Standard wound care protocols
        - Regular follow-up as scheduled
        """
    elif risk_level == 'medium':
        interpretation = """
        **Moderate risk of post-operative infection detected.**

        **Recommendations:**
        - Enhanced clinical monitoring recommended
        - Consider additional laboratory tests (CRP, ESR, WBC)
        - Correlate with clinical signs and symptoms
        - Close follow-up in 24-48 hours
        """
    else:
        interpretation = """
        **High risk of post-operative infection detected.**

        **Recommendations:**
        - **Immediate clinical evaluation recommended**
        - Comprehensive laboratory workup (CRP, ESR, WBC, blood cultures)
        - Consider imaging studies (MRI if clinically indicated)
        - Evaluate for signs of infection (fever, wound drainage, pain)
        - Consider infectious disease consultation
        - May require antibiotic therapy or surgical intervention
        """

    st.markdown(interpretation)

    # Disclaimer
    st.markdown("---")
    st.warning("""
    **⚠️ IMPORTANT DISCLAIMER**

    This AI-based prediction is a **supplementary tool only** and should not be used as the sole basis
    for clinical decisions. All results must be reviewed by qualified healthcare professionals in
    conjunction with:
    - Complete clinical examination
    - Laboratory findings
    - Patient history and risk factors
    - Other imaging studies
    - Clinical judgment
    """)


def generate_pdf_report_bytes(result, image_path=None):
    """Generate PDF report and return as bytes."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.lib import colors
        from datetime import datetime

        # Create PDF in memory
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []

        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1f77b4'),
            spaceAfter=30
        )
        story.append(Paragraph("Post-ACDF Infection Risk Assessment", title_style))
        story.append(Spacer(1, 0.2 * inch))

        # Metadata
        story.append(Paragraph(f"<b>Date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
        if image_path:
            story.append(Paragraph(f"<b>Image:</b> {image_path}", styles['Normal']))
        story.append(Spacer(1, 0.3 * inch))

        # Results
        story.append(Paragraph("<b>PREDICTION RESULTS</b>", styles['Heading2']))
        story.append(Spacer(1, 0.1 * inch))

        data = [
            ['Metric', 'Value'],
            ['Infection Probability', f"{result['probability']:.1%}"],
            ['Risk Level', result['risk_level'].upper()],
            ['Prediction', result['prediction']]
        ]

        if 'uncertainty' in result:
            data.append(['Uncertainty', f"{result['uncertainty']:.3f}"])

        table = Table(data, colWidths=[3 * inch, 3 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))

        story.append(table)
        story.append(Spacer(1, 0.3 * inch))

        # Clinical interpretation
        story.append(Paragraph("<b>CLINICAL INTERPRETATION</b>", styles['Heading2']))
        story.append(Spacer(1, 0.1 * inch))

        if result['risk_level'] == 'low':
            interpretation = "Low risk of post-operative infection. Continue routine monitoring."
        elif result['risk_level'] == 'medium':
            interpretation = "Moderate risk of post-operative infection. Consider enhanced monitoring and clinical correlation."
        else:
            interpretation = "High risk of post-operative infection. Recommend immediate clinical evaluation and appropriate intervention."

        story.append(Paragraph(interpretation, styles['Normal']))
        story.append(Spacer(1, 0.2 * inch))

        # Disclaimer
        story.append(Paragraph("<b>DISCLAIMER</b>", styles['Heading3']))
        disclaimer_text = """
        This prediction is generated by an AI model and should be used as a supplementary tool only.
        Clinical decisions should be made by qualified healthcare professionals based on comprehensive
        patient evaluation, including clinical examination, laboratory findings, and other imaging studies.
        """
        story.append(Paragraph(disclaimer_text, styles['Normal']))

        # Build PDF
        doc.build(story)

        # Get PDF bytes
        pdf_bytes = buffer.getvalue()
        buffer.close()

        return pdf_bytes

    except Exception as e:
        st.error(f"Error generating PDF: {str(e)}")
        return None


def main():
    """Main Streamlit application."""

    # Header
    st.markdown('<h1 class="main-header">🏥 Post-ACDF Infection Detection System</h1>', unsafe_allow_html=True)
    st.markdown("""
    <p style="text-align: center; font-size: 1.2rem; color: #666;">
    AI-powered analysis of cervical spine X-rays for post-operative infection risk assessment
    </p>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This application uses deep learning to analyze lateral cervical spine X-rays
        and predict the risk of post-operative infection following ACDF surgery.

        **Features:**
        - Infection probability prediction
        - Risk stratification (Low/Medium/High)
        - Visual attention heatmaps (Grad-CAM)
        - Uncertainty quantification
        - Clinical report generation
        """)

        st.markdown("---")
        st.header("📋 Instructions")
        st.markdown("""
        1. Upload a lateral cervical spine X-ray
        2. Click "Analyze X-ray"
        3. Review the results and interpretation
        4. Download the clinical report (optional)

        **Supported formats:**
        - PNG, JPG, JPEG
        - DICOM (.dcm)
        """)

        st.markdown("---")
        st.header("⚙️ Settings")
        show_gradcam = st.checkbox("Show Grad-CAM visualization", value=True)
        show_uncertainty = st.checkbox("Show uncertainty estimate", value=True)

    # Load model
    with st.spinner("Loading model..."):
        predictor, config, checkpoint = load_model_and_config()

    if predictor is None:
        st.stop()

    # Success message
    st.success("✅ Model loaded successfully!")

    if checkpoint:
        st.info(f"📊 Model trained for {checkpoint.get('epoch', 'N/A')} epochs")

    st.markdown("---")

    # File uploader
    st.markdown("## 📤 Upload X-ray Image")
    uploaded_file = st.file_uploader(
        "Choose a cervical spine X-ray (lateral view)",
        type=['png', 'jpg', 'jpeg', 'dcm'],
        help="Upload a lateral cervical spine X-ray in PNG, JPG, or DICOM format"
    )

    if uploaded_file is not None:
        # Display uploaded image info
        st.markdown(f"**Filename:** {uploaded_file.name}")
        st.markdown(f"**File size:** {uploaded_file.size / 1024:.2f} KB")

        # Process image
        with st.spinner("Processing image..."):
            original_image = process_uploaded_image(uploaded_file)

        if original_image is not None:
            # Display original image
            st.image(original_image, caption="Uploaded X-ray", width=400)

            # Analyze button
            if st.button("🔬 Analyze X-ray", type="primary"):
                with st.spinner("Analyzing X-ray... This may take a few seconds."):
                    try:
                        # Make prediction
                        # Save temp image
                        temp_path = f"temp_{uploaded_file.name}"
                        cv2.imwrite(temp_path, cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR))

                        result = predictor.predict_single(
                            temp_path,
                            return_uncertainty=show_uncertainty
                        )

                        # Generate Grad-CAM if requested
                        heatmap = None
                        if show_gradcam:
                            _, heatmap = predictor.generate_gradcam(temp_path)

                        # Clean up temp file
                        Path(temp_path).unlink(missing_ok=True)

                        # Display results
                        display_prediction_results(result, original_image, heatmap)

                        # Download button for PDF report
                        st.markdown("---")
                        st.markdown("## 📄 Download Report")

                        pdf_bytes = generate_pdf_report_bytes(result, uploaded_file.name)

                        if pdf_bytes:
                            st.download_button(
                                label="📥 Download PDF Report",
                                data=pdf_bytes,
                                file_name=f"infection_risk_report_{uploaded_file.name}.pdf",
                                mime="application/pdf"
                            )

                    except Exception as e:
                        st.error(f"Error during analysis: {str(e)}")
                        st.exception(e)

    else:
        # Instructions when no file uploaded
        st.info("👆 Please upload a cervical spine X-ray to begin analysis")

        # Example/demo section
        with st.expander("📖 See example workflow"):
            st.markdown("""
            ### Example Workflow

            1. **Upload Image**: Select a lateral cervical spine X-ray from your system
            2. **Analyze**: Click the "Analyze X-ray" button
            3. **Review Results**:
               - Check the infection probability percentage
               - Review the risk level (Low/Medium/High)
               - Examine the Grad-CAM heatmap showing areas of interest
            4. **Clinical Decision**: Use the AI prediction along with:
               - Clinical examination
               - Laboratory results
               - Patient history
               - Other diagnostic findings
            5. **Documentation**: Download the PDF report for medical records

            ### Understanding Results

            - **Low Risk (0-30%)**: Routine post-operative care
            - **Medium Risk (30-70%)**: Enhanced monitoring recommended
            - **High Risk (70-100%)**: Immediate clinical evaluation recommended

            ### Grad-CAM Visualization

            The heatmap shows which regions of the X-ray the model focused on:
            - **Red areas**: High attention (potential areas of concern)
            - **Blue areas**: Low attention

            This helps clinicians understand the model's reasoning.
            """)


if __name__ == "__main__":
    main()
