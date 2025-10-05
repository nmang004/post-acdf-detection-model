"""
Streamlit Demo App for Post-ACDF Infection Detection - Enhanced UI
Demo version - works without a trained model
"""

import streamlit as st
import sys
sys.path.append('.')

import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from src.utils.ui_components import (
    apply_custom_css, render_header, render_risk_card,
    render_metric_cards, render_section_header, render_info_box,
    render_clinical_interpretation, render_disclaimer, render_demo_badge
)

# Page configuration
st.set_page_config(
    page_title="Post-ACDF Infection Detection (Demo)",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply custom CSS
apply_custom_css()


def process_uploaded_image(uploaded_file):
    """Process uploaded image file."""
    try:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            st.error("Failed to read image. Please upload a valid image file.")
            return None

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
        return None


def generate_demo_heatmap(image_shape):
    """Generate a demo heatmap for visualization."""
    h, w = image_shape[:2]
    y, x = np.ogrid[0:h, 0:w]

    # Create realistic-looking hotspots
    hotspot1 = np.exp(-((x - w*0.3)**2 + (y - h*0.4)**2) / (h*w*0.01))
    hotspot2 = np.exp(-((x - w*0.6)**2 + (y - h*0.5)**2) / (h*w*0.008))
    hotspot3 = np.exp(-((x - w*0.45)**2 + (y - h*0.3)**2) / (h*w*0.012))

    heatmap = (hotspot1 + hotspot2 * 0.8 + hotspot3 * 0.5)
    heatmap = heatmap / heatmap.max()

    return heatmap


def generate_demo_prediction():
    """Generate demo prediction results."""
    prob = np.random.uniform(0.15, 0.85)

    if prob < 0.3:
        risk_level = 'low'
    elif prob < 0.7:
        risk_level = 'medium'
    else:
        risk_level = 'high'

    prediction = 'Infection' if prob >= 0.5 else 'No Infection'
    uncertainty = np.random.uniform(0.05, 0.15)

    return {
        'probability': prob,
        'risk_level': risk_level,
        'prediction': prediction,
        'uncertainty': uncertainty
    }


def display_prediction_results(result, original_image, heatmap=None):
    """Display prediction results with enhanced UI."""

    # Results section
    render_section_header("Analysis Results", "fa-chart-bar")

    # Risk card
    render_risk_card(
        result['risk_level'],
        result['probability'],
        result['prediction'],
        result.get('uncertainty')
    )

    # Metrics
    st.markdown("<br>", unsafe_allow_html=True)
    render_metric_cards([
        ("Infection Probability", f"{result['probability']:.1%}", "Likelihood of infection"),
        ("Risk Category", result['risk_level'].upper(), "Clinical risk stratification"),
        ("Confidence", f"{(1-result['uncertainty'])*100:.1f}%", "Model confidence in prediction")
    ])

    # Visualization
    render_section_header("Visual Analysis", "fa-search")

    if heatmap is not None:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### Original X-ray")
            st.image(original_image, use_container_width=True)

        with col2:
            st.markdown("#### Attention Heatmap")
            fig, ax = plt.subplots(figsize=(8, 8))
            im = ax.imshow(heatmap, cmap='jet')
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            st.pyplot(fig)
            plt.close()

        with col3:
            st.markdown("#### Overlay Analysis")
            display_image = original_image.astype(np.uint8)
            heatmap_resized = cv2.resize(heatmap, (display_image.shape[1], display_image.shape[0]))
            heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
            overlaid = cv2.addWeighted(display_image, 0.5, heatmap_colored, 0.5, 0)
            st.image(overlaid, use_container_width=True)

        st.markdown("""
        <div style='text-align: center; color: #6c757d; margin-top: 1rem; font-size: 0.9rem;'>
            <em><i class="fas fa-info-circle"></i> Red areas indicate regions of high attention. The model focuses on these areas when making predictions.</em>
        </div>
        """, unsafe_allow_html=True)

    # Clinical interpretation
    render_section_header("Clinical Interpretation", "fa-hospital")
    render_clinical_interpretation(result['risk_level'])

    # Demo notice
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("""
    **Demo Mode Notice**

    This is a demonstration with simulated results. In production with a trained model,
    real AI predictions would be displayed here based on actual X-ray analysis.
    """)

    # Disclaimer
    render_disclaimer()


def main():
    """Main Streamlit application."""

    # Demo badge
    render_demo_badge()

    # Header
    render_header(
        "Post-ACDF Infection Detection System",
        "AI-powered analysis for post-operative infection risk assessment"
    )

    # Welcome message
    render_info_box(
        "Welcome to the Demo Interface",
        """
        This is a demonstration of the web interface. Upload any image to see how the
        system works. The predictions shown are simulated for demonstration purposes.
        To use real AI predictions, train a model and run the full application.
        """
    )

    # Sidebar
    with st.sidebar:
        st.markdown("### About This System")
        st.markdown("""
        This application uses deep learning to analyze lateral cervical spine X-rays
        and predict post-operative infection risk following ACDF surgery.

        **Key Features:**
        - Infection probability prediction
        - Risk stratification (Low/Medium/High)
        - Grad-CAM attention visualization
        - Uncertainty quantification
        - Clinical report generation
        """)

        st.markdown("---")
        st.markdown("### How to Use")
        st.markdown("""
        1. **Upload** a lateral cervical spine X-ray
        2. **Click** "Analyze X-ray (Demo)"
        3. **Review** results and interpretation
        4. **Download** PDF report (in full version)

        **Supported formats:** PNG, JPG, JPEG
        """)

        st.markdown("---")
        st.markdown("### Display Settings")
        show_gradcam = st.checkbox("Show Grad-CAM visualization", value=True, help="Display attention heatmaps")
        show_metrics = st.checkbox("Show detailed metrics", value=True, help="Display performance metrics")

        st.markdown("---")
        st.markdown("### Next Steps")
        st.markdown("""
        **To use the real AI model:**

        1. Prepare your dataset
        2. Train the model:
        ```bash
        python train.py
        ```
        3. Run full app:
        ```bash
        streamlit run app.py
        ```
        """)

    st.markdown("---")

    # File uploader
    render_section_header("Upload X-ray Image", "fa-upload")

    st.markdown("""
    <div style='text-align: center; color: #6c757d; margin-bottom: 1rem;'>
        Upload a lateral cervical spine X-ray (or any image for demo purposes)
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['png', 'jpg', 'jpeg'],
        help="Drag and drop or click to browse",
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        # Display file info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Filename", uploaded_file.name[:20] + "..." if len(uploaded_file.name) > 20 else uploaded_file.name)
        with col2:
            st.metric("File Size", f"{uploaded_file.size / 1024:.1f} KB")
        with col3:
            st.metric("Format", uploaded_file.type.split('/')[-1].upper())

        # Process image
        with st.spinner("Processing image..."):
            original_image = process_uploaded_image(uploaded_file)

        if original_image is not None:
            # Display original image
            st.markdown("<br>", unsafe_allow_html=True)
            col1, col2, col3 = st.columns([1,2,1])
            with col2:
                st.image(original_image, caption="Uploaded Image", use_container_width=True)

            # Analyze button
            st.markdown("<br>", unsafe_allow_html=True)
            col1, col2, col3 = st.columns([1,1,1])
            with col2:
                analyze_button = st.button(
                    "Analyze X-ray (Demo)",
                    type="primary",
                    use_container_width=True
                )

            if analyze_button:
                # Progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()

                status_text.text("Preprocessing image...")
                progress_bar.progress(25)

                status_text.text("Running AI analysis...")
                progress_bar.progress(50)

                # Generate demo results
                result = generate_demo_prediction()

                status_text.text("Generating visualizations...")
                progress_bar.progress(75)

                # Generate demo heatmap
                heatmap = None
                if show_gradcam:
                    heatmap = generate_demo_heatmap(original_image.shape)

                progress_bar.progress(100)
                status_text.text("Analysis complete!")

                import time
                time.sleep(0.5)
                progress_bar.empty()
                status_text.empty()

                # Display results
                st.markdown("<br>", unsafe_allow_html=True)
                display_prediction_results(result, original_image, heatmap)

    else:
        # Instructions when no file uploaded
        st.markdown("""
        <div style='text-align: center; padding: 3rem; background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%);
                    border-radius: 1rem; margin: 2rem 0;'>
            <h3 style='color: #2c5282;'><i class="fas fa-cloud-upload-alt" style='font-size: 3rem; margin-bottom: 1rem; display: block;'></i>Upload an image to begin analysis</h3>
            <p style='color: #6c757d;'>Drag and drop or click the upload box above</p>
        </div>
        """, unsafe_allow_html=True)

        # Example workflow
        with st.expander("See example workflow", expanded=False):
            st.markdown("""
            ### Example Analysis Workflow

            1. **Upload Image**
               - Select a lateral cervical spine X-ray
               - Supported formats: PNG, JPG, JPEG, DICOM

            2. **Analyze**
               - Click the "Analyze X-ray" button
               - Wait 5-10 seconds for processing

            3. **Review Results**
               - Check infection probability
               - Review risk level classification
               - Examine Grad-CAM attention heatmap

            4. **Clinical Decision**
               - Correlate with clinical findings
               - Consider patient history
               - Review laboratory results
               - Make informed clinical decision

            5. **Documentation**
               - Download PDF report (in full version)
               - Attach to medical records
               - Share with care team

            ### Understanding the Visualization

            **Grad-CAM Heatmap:**
            - **Red areas**: High attention (model focuses here)
            - **Yellow areas**: Moderate attention
            - **Blue areas**: Low attention

            This helps clinicians understand which parts of the X-ray the AI
            model considers important for its prediction.
            """)


if __name__ == "__main__":
    main()
