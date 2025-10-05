"""
Enhanced UI components for Streamlit app - Professional Design
Clean, emoji-free medical interface
"""

import streamlit as st


def apply_custom_css():
    """Apply custom CSS for enhanced UI without emojis."""
    st.markdown("""
    <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css');

        /* Global Styles */
        * {
            font-family: 'Inter', sans-serif;
        }

        /* Main Header */
        .main-header {
            background: linear-gradient(135deg, #2c5282 0%, #1a365d 100%);
            color: white;
            padding: 2.5rem 2rem;
            border-radius: 1rem;
            text-align: center;
            margin-bottom: 2rem;
            box-shadow: 0 10px 40px rgba(44, 82, 130, 0.3);
        }

        .main-header h1 {
            font-size: 2.5rem;
            font-weight: 700;
            margin: 0;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
            letter-spacing: -0.5px;
        }

        .main-header p {
            font-size: 1.1rem;
            margin: 0.5rem 0 0 0;
            opacity: 0.95;
            font-weight: 400;
        }

        .header-icon {
            font-size: 3rem;
            margin-bottom: 1rem;
            opacity: 0.9;
        }

        /* Risk Cards */
        .risk-card {
            padding: 2rem;
            border-radius: 1rem;
            margin: 1.5rem 0;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.12);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
            border-left: 6px solid;
        }

        .risk-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.18);
        }

        .risk-low {
            background: linear-gradient(135deg, #e6f4ea 0%, #d4edda 100%);
            border-left-color: #34a853;
        }

        .risk-medium {
            background: linear-gradient(135deg, #fef7e0 0%, #fff3cd 100%);
            border-left-color: #fbbc04;
        }

        .risk-high {
            background: linear-gradient(135deg, #fce8e6 0%, #f8d7da 100%);
            border-left-color: #ea4335;
        }

        .risk-card h2 {
            margin: 0 0 1rem 0;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .risk-card h3 {
            margin: 0.5rem 0;
            font-weight: 500;
        }

        .risk-icon {
            width: 40px;
            height: 40px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 1.2rem;
            color: white;
        }

        .risk-icon-low { background-color: #34a853; }
        .risk-icon-medium { background-color: #fbbc04; }
        .risk-icon-high { background-color: #ea4335; }

        /* Metric Cards */
        .metric-card {
            background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%);
            padding: 1.5rem;
            border-radius: 0.8rem;
            text-align: center;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
            border: 2px solid #e9ecef;
            transition: all 0.3s ease;
        }

        .metric-card:hover {
            border-color: #2c5282;
            box-shadow: 0 6px 20px rgba(44, 82, 130, 0.2);
        }

        .metric-value {
            font-size: 2.5rem;
            font-weight: 700;
            color: #2c5282;
            margin: 0.5rem 0;
        }

        .metric-label {
            font-size: 0.95rem;
            color: #6c757d;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            font-weight: 500;
        }

        .metric-icon {
            font-size: 1.5rem;
            color: #2c5282;
            margin-bottom: 0.5rem;
        }

        /* Section Headers */
        .section-header {
            color: #2c3e50;
            font-size: 1.8rem;
            font-weight: 600;
            margin: 2rem 0 1rem 0;
            padding-bottom: 0.5rem;
            border-bottom: 3px solid #2c5282;
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }

        .section-icon {
            color: #2c5282;
            font-size: 1.5rem;
        }

        /* Info Box */
        .info-box {
            background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
            padding: 1.5rem;
            border-radius: 0.8rem;
            border-left: 5px solid #1976d2;
            margin: 1rem 0;
            box-shadow: 0 4px 12px rgba(25, 118, 210, 0.15);
        }

        .info-box h4 {
            color: #1565c0;
            margin-top: 0;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        /* Button Styling */
        .stButton > button {
            background: linear-gradient(135deg, #2c5282 0%, #1a365d 100%);
            color: white;
            border: none;
            padding: 0.8rem 2.5rem;
            font-size: 1.1rem;
            font-weight: 600;
            border-radius: 0.5rem;
            box-shadow: 0 4px 15px rgba(44, 82, 130, 0.4);
            transition: all 0.3s ease;
        }

        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(44, 82, 130, 0.5);
        }

        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f8f9fa 0%, #ffffff 100%);
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #2c3e50;
        }

        /* Progress Bar */
        .stProgress > div > div {
            background: linear-gradient(90deg, #2c5282 0%, #1a365d 100%);
        }

        /* Divider */
        hr {
            margin: 2rem 0;
            border: none;
            height: 2px;
            background: linear-gradient(90deg, transparent, #2c5282, transparent);
        }

        /* Clinical Interpretation */
        .clinical-box {
            background: linear-gradient(135deg, #f1f3f5 0%, #ffffff 100%);
            padding: 2rem;
            border-radius: 1rem;
            border-left: 5px solid #2c5282;
            margin: 1.5rem 0;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
        }

        .clinical-box h3 {
            color: #2c3e50;
            margin-top: 0;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .clinical-box ul {
            color: #495057;
            line-height: 1.8;
        }

        /* Warning Box */
        .warning-box {
            background: linear-gradient(135deg, #fff9e6 0%, #ffeaa7 100%);
            padding: 1.5rem;
            border-radius: 0.8rem;
            border-left: 5px solid #f39c12;
            margin: 1.5rem 0;
            box-shadow: 0 4px 12px rgba(243, 156, 18, 0.2);
        }

        .warning-box h4 {
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        /* Demo Badge */
        .demo-badge {
            background: linear-gradient(135deg, #17a2b8 0%, #138496 100%);
            color: white;
            padding: 0.6rem 1.5rem;
            border-radius: 2rem;
            display: inline-block;
            font-weight: 600;
            box-shadow: 0 4px 12px rgba(23, 162, 184, 0.3);
            margin-bottom: 1rem;
        }

        /* Animation */
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .fade-in {
            animation: fadeIn 0.6s ease-out;
        }

        /* File Upload */
        [data-testid="stFileUploader"] {
            background: white;
            padding: 2rem;
            border-radius: 1rem;
            border: 2px dashed #ced4da;
        }

        [data-testid="stFileUploader"]:hover {
            border-color: #2c5282;
        }

        /* Icon Utilities */
        .icon-circle {
            width: 50px;
            height: 50px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 1.5rem;
        }

        .icon-primary { background-color: #2c5282; color: white; }
        .icon-success { background-color: #34a853; color: white; }
        .icon-warning { background-color: #fbbc04; color: white; }
        .icon-danger { background-color: #ea4335; color: white; }
        .icon-info { background-color: #1976d2; color: white; }
    </style>
    """, unsafe_allow_html=True)


def render_header(title="Post-ACDF Infection Detection System", subtitle="AI-powered cervical spine X-ray analysis"):
    """Render enhanced header without emojis."""
    st.markdown(f"""
    <div class="main-header fade-in">
        <div class="header-icon">
            <i class="fas fa-hospital-alt"></i>
        </div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def render_risk_card(risk_level, probability, prediction, uncertainty=None):
    """Render enhanced risk assessment card without emojis."""

    risk_config = {
        'low': {
            'class': 'risk-low',
            'icon': 'fa-check-circle',
            'icon_class': 'risk-icon-low',
            'color': '#34a853',
            'title': 'Low Risk'
        },
        'medium': {
            'class': 'risk-medium',
            'icon': 'fa-exclamation-triangle',
            'icon_class': 'risk-icon-medium',
            'color': '#fbbc04',
            'title': 'Medium Risk'
        },
        'high': {
            'class': 'risk-high',
            'icon': 'fa-exclamation-circle',
            'icon_class': 'risk-icon-high',
            'color': '#ea4335',
            'title': 'High Risk'
        }
    }

    config = risk_config.get(risk_level, risk_config['medium'])

    uncertainty_html = ""
    if uncertainty is not None:
        uncertainty_html = f"<p style='margin: 0.5rem 0 0 0; font-size: 1rem; opacity: 0.9;'>Model Uncertainty: {uncertainty:.3f}</p>"

    st.markdown(f"""
    <div class="risk-card {config['class']} fade-in">
        <h2 style="color: {config['color']};">
            <span class="risk-icon {config['icon_class']}">
                <i class="fas {config['icon']}"></i>
            </span>
            {config['title']}
        </h2>
        <h3 style="font-size: 2rem;">Infection Probability: {probability:.1%}</h3>
        <p style="font-size: 1.2rem; margin: 0.5rem 0 0 0;"><strong>Prediction:</strong> {prediction}</p>
        {uncertainty_html}
    </div>
    """, unsafe_allow_html=True)


def render_metric_cards(metrics):
    """Render metric cards in columns without emojis."""
    icons = {
        'Infection Probability': 'fa-percent',
        'Risk Category': 'fa-chart-bar',
        'Confidence': 'fa-thumbs-up',
        'Uncertainty': 'fa-question-circle'
    }

    cols = st.columns(len(metrics))

    for col, (label, value, help_text) in zip(cols, metrics):
        icon = icons.get(label, 'fa-info-circle')
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">
                    <i class="fas {icon}"></i>
                </div>
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)


def render_section_header(text, icon_name="fa-chart-line"):
    """Render section header with Font Awesome icon."""
    st.markdown(f"""
    <h2 class="section-header">
        <i class="fas {icon_name} section-icon"></i>
        {text}
    </h2>
    """, unsafe_allow_html=True)


def render_info_box(title, content):
    """Render info box without emojis."""
    st.markdown(f"""
    <div class="info-box">
        <h4>
            <i class="fas fa-info-circle"></i>
            {title}
        </h4>
        <p>{content}</p>
    </div>
    """, unsafe_allow_html=True)


def render_clinical_interpretation(risk_level):
    """Render clinical interpretation based on risk level."""

    interpretations = {
        'low': {
            'title': 'Low Risk Assessment',
            'icon': 'fa-check-circle',
            'recommendations': [
                'Continue routine post-operative monitoring',
                'Standard wound care protocols',
                'Regular follow-up as scheduled',
                'Monitor for any changes in symptoms'
            ]
        },
        'medium': {
            'title': 'Moderate Risk Assessment',
            'icon': 'fa-exclamation-triangle',
            'recommendations': [
                'Enhanced clinical monitoring recommended',
                'Consider additional laboratory tests (CRP, ESR, WBC)',
                'Correlate findings with clinical signs and symptoms',
                'Close follow-up in 24-48 hours',
                'Document all clinical findings'
            ]
        },
        'high': {
            'title': 'High Risk Assessment',
            'icon': 'fa-exclamation-circle',
            'recommendations': [
                '<strong>Immediate clinical evaluation recommended</strong>',
                'Comprehensive laboratory workup (CRP, ESR, WBC, blood cultures)',
                'Consider advanced imaging (MRI if clinically indicated)',
                'Thorough evaluation for infection signs (fever, wound drainage, pain)',
                'Consider infectious disease consultation',
                'May require antibiotic therapy or surgical intervention'
            ]
        }
    }

    interp = interpretations.get(risk_level, interpretations['medium'])
    recommendations_html = "".join([f"<li>{rec}</li>" for rec in interp['recommendations']])

    st.markdown(f"""
    <div class="clinical-box fade-in">
        <h3>
            <i class="fas {interp['icon']}"></i>
            {interp['title']}
        </h3>
        <p><strong>Clinical Recommendations:</strong></p>
        <ul>
            {recommendations_html}
        </ul>
    </div>
    """, unsafe_allow_html=True)


def render_disclaimer():
    """Render medical disclaimer."""
    st.markdown("""
    <div class="warning-box">
        <h4>
            <i class="fas fa-exclamation-triangle"></i>
            IMPORTANT MEDICAL DISCLAIMER
        </h4>
        <p>
            This AI-based prediction is a <strong>supplementary clinical tool only</strong>.
            All results must be reviewed by qualified healthcare professionals in conjunction with:
        </p>
        <ul>
            <li>Complete clinical examination</li>
            <li>Laboratory findings</li>
            <li>Patient history and risk factors</li>
            <li>Other imaging studies</li>
            <li>Professional medical judgment</li>
        </ul>
        <p style="margin-top: 1rem;">
            <strong>This tool does not replace clinical decision-making.</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_demo_badge():
    """Render demo mode badge."""
    st.markdown("""
    <div class="demo-badge">
        <i class="fas fa-flask"></i> DEMO MODE - Interface Preview
    </div>
    """, unsafe_allow_html=True)
