"""
🏥 Cancer Detection Streamlit Frontend
======================================
A modern, user-friendly Streamlit interface for breast cancer prediction
using multiple ML models (Logistic Regression, Random Forest, Decision Tree).
"""

import streamlit as st
import requests
import json
from typing import Dict, Optional
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os
from dotenv import load_dotenv
load_dotenv()

# ============================================================================
# Configuration
# ============================================================================

st.set_page_config(
    page_title="Cancer Detection System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Backend API URL
API_BASE_URL = os.getenv("BACK")

# Feature names and descriptions
FEATURE_INFO = {
    "Mean Features": {
        "radius_mean": {"min": 6.0, "max": 30.0, "default": 14.0, "desc": "Mean radius"},
        "texture_mean": {"min": 9.0, "max": 40.0, "default": 19.0, "desc": "Mean texture"},
        "perimeter_mean": {"min": 40.0, "max": 200.0, "default": 92.0, "desc": "Mean perimeter"},
        "area_mean": {"min": 140.0, "max": 2500.0, "default": 655.0, "desc": "Mean area"},
        "smoothness_mean": {"min": 0.05, "max": 0.16, "default": 0.096, "desc": "Mean smoothness"},
        "compactness_mean": {"min": 0.01, "max": 0.35, "default": 0.104, "desc": "Mean compactness"},
        "concavity_mean": {"min": 0.0, "max": 0.43, "default": 0.088, "desc": "Mean concavity"},
        "concave_points_mean": {"min": 0.0, "max": 0.20, "default": 0.048, "desc": "Mean concave points"},
        "symmetry_mean": {"min": 0.10, "max": 0.30, "default": 0.181, "desc": "Mean symmetry"},
        "fractal_dimension_mean": {"min": 0.05, "max": 0.10, "default": 0.062, "desc": "Mean fractal dimension"},
    },
    "Standard Error Features": {
        "radius_se": {"min": 0.1, "max": 3.0, "default": 0.4, "desc": "SE radius"},
        "texture_se": {"min": 0.3, "max": 5.0, "default": 1.2, "desc": "SE texture"},
        "perimeter_se": {"min": 0.7, "max": 22.0, "default": 2.8, "desc": "SE perimeter"},
        "area_se": {"min": 6.0, "max": 542.0, "default": 40.0, "desc": "SE area"},
        "smoothness_se": {"min": 0.001, "max": 0.03, "default": 0.007, "desc": "SE smoothness"},
        "compactness_se": {"min": 0.002, "max": 0.14, "default": 0.025, "desc": "SE compactness"},
        "concavity_se": {"min": 0.0, "max": 0.40, "default": 0.031, "desc": "SE concavity"},
        "concave_points_se": {"min": 0.0, "max": 0.05, "default": 0.011, "desc": "SE concave points"},
        "symmetry_se": {"min": 0.007, "max": 0.08, "default": 0.020, "desc": "SE symmetry"},
        "fractal_dimension_se": {"min": 0.0008, "max": 0.03, "default": 0.003, "desc": "SE fractal dimension"},
    },
    "Worst Features": {
        "radius_worst": {"min": 7.0, "max": 37.0, "default": 16.0, "desc": "Worst radius"},
        "texture_worst": {"min": 12.0, "max": 50.0, "default": 25.0, "desc": "Worst texture"},
        "perimeter_worst": {"min": 50.0, "max": 252.0, "default": 107.0, "desc": "Worst perimeter"},
        "area_worst": {"min": 185.0, "max": 4254.0, "default": 880.0, "desc": "Worst area"},
        "smoothness_worst": {"min": 0.07, "max": 0.22, "default": 0.132, "desc": "Worst smoothness"},
        "compactness_worst": {"min": 0.02, "max": 1.06, "default": 0.254, "desc": "Worst compactness"},
        "concavity_worst": {"min": 0.0, "max": 1.25, "default": 0.272, "desc": "Worst concavity"},
        "concave_points_worst": {"min": 0.0, "max": 0.29, "default": 0.114, "desc": "Worst concave points"},
        "symmetry_worst": {"min": 0.15, "max": 0.66, "default": 0.290, "desc": "Worst symmetry"},
        "fractal_dimension_worst": {"min": 0.05, "max": 0.21, "default": 0.083, "desc": "Worst fractal dimension"},
    }
}

# Sample data for quick testing
SAMPLE_BENIGN = {
    "radius_mean": 11.42, "texture_mean": 20.38, "perimeter_mean": 77.58, "area_mean": 386.1,
    "smoothness_mean": 0.1425, "compactness_mean": 0.2839, "concavity_mean": 0.2414,
    "concave_points_mean": 0.1052, "symmetry_mean": 0.2597, "fractal_dimension_mean": 0.09744,
    "radius_se": 0.4956, "texture_se": 1.156, "perimeter_se": 3.445, "area_se": 27.23,
    "smoothness_se": 0.009110, "compactness_se": 0.07458, "concavity_se": 0.05661,
    "concave_points_se": 0.01867, "symmetry_se": 0.05963, "fractal_dimension_se": 0.009208,
    "radius_worst": 14.91, "texture_worst": 26.50, "perimeter_worst": 98.87, "area_worst": 567.7,
    "smoothness_worst": 0.2098, "compactness_worst": 0.8663, "concavity_worst": 0.6869,
    "concave_points_worst": 0.2575, "symmetry_worst": 0.6638, "fractal_dimension_worst": 0.1730
}

SAMPLE_MALIGNANT = {
    "radius_mean": 17.99, "texture_mean": 10.38, "perimeter_mean": 122.8, "area_mean": 1001.0,
    "smoothness_mean": 0.1184, "compactness_mean": 0.2776, "concavity_mean": 0.3001,
    "concave_points_mean": 0.1471, "symmetry_mean": 0.2419, "fractal_dimension_mean": 0.07871,
    "radius_se": 1.095, "texture_se": 0.9053, "perimeter_se": 8.589, "area_se": 153.4,
    "smoothness_se": 0.006399, "compactness_se": 0.04904, "concavity_se": 0.05373,
    "concave_points_se": 0.01587, "symmetry_se": 0.03003, "fractal_dimension_se": 0.006193,
    "radius_worst": 25.38, "texture_worst": 17.33, "perimeter_worst": 184.6, "area_worst": 2019.0,
    "smoothness_worst": 0.1622, "compactness_worst": 0.6656, "concavity_worst": 0.7119,
    "concave_points_worst": 0.2654, "symmetry_worst": 0.4601, "fractal_dimension_worst": 0.1189
}

# ============================================================================
# Custom CSS Styling
# ============================================================================

def apply_custom_css():
    """Apply custom CSS for a modern, medical-themed interface."""
    st.markdown("""
        <style>
        /* Import Google Font */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
        
        /* Global Styles */
        * {
            font-family: 'Inter', sans-serif;
        }
        
        /* Main container */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        
        /* Header styling */
        .main-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 1rem;
            text-align: center;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        
        .main-header h1 {
            font-size: 2.5rem;
            font-weight: 700;
            margin: 0;
        }
        
        .main-header p {
            font-size: 1.1rem;
            margin-top: 0.5rem;
            opacity: 0.95;
        }
        
        /* Card styling */
        .prediction-card {
            background: white;
            padding: 1.5rem;
            border-radius: 1rem;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            margin-bottom: 1rem;
            border-left: 4px solid #667eea;
            transition: transform 0.2s;
        }
        
        .prediction-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(0,0,0,0.15);
        }
        
        /* Malignant styling */
        .malignant {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 1rem;
            text-align: center;
            font-size: 1.3rem;
            font-weight: 600;
            animation: pulse 2s ease-in-out infinite;
        }
        
        /* Benign styling */
        .benign {
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 1rem;
            text-align: center;
            font-size: 1.3rem;
            font-weight: 600;
        }
        
        /* Consensus card */
        .consensus-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 2rem;
            border-radius: 1rem;
            text-align: center;
            margin-top: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        
        .consensus-card h2 {
            font-size: 2rem;
            margin: 0;
            font-weight: 700;
        }
        
        /* Confidence bar */
        .confidence-container {
            margin-top: 1rem;
        }
        
        .confidence-bar {
            background: rgba(255,255,255,0.2);
            border-radius: 10px;
            height: 30px;
            overflow: hidden;
            position: relative;
        }
        
        .confidence-fill {
            background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
            height: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: 600;
            transition: width 0.5s ease;
        }
        
        /* Pulse animation */
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.85; }
        }
        
        /* Info box */
        .info-box {
            background: #f0f4ff;
            border-left: 4px solid #667eea;
            padding: 1rem;
            border-radius: 0.5rem;
            margin: 1rem 0;
        }
        
        /* Button styling */
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            font-weight: 600;
            border: none;
            padding: 0.75rem 2rem;
            border-radius: 0.5rem;
            transition: all 0.3s;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        
        /* Model comparison table */
        .comparison-table {
            width: 100%;
            border-collapse: collapse;
            margin: 1rem 0;
        }
        
        .comparison-table th {
            background: #667eea;
            color: white;
            padding: 1rem;
            text-align: left;
        }
        
        .comparison-table td {
            padding: 0.75rem 1rem;
            border-bottom: 1px solid #e0e0e0;
        }
        
        .comparison-table tr:hover {
            background: #f5f5f5;
        }
        </style>
    """, unsafe_allow_html=True)

# ============================================================================
# API Functions
# ============================================================================

def check_api_health() -> bool:
    """Check if the FastAPI backend is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def get_prediction_all_models(features: Dict) -> Optional[Dict]:
    """Get predictions from all models."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict/all",
            json=features,
            timeout=10
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Error getting prediction: {str(e)}")
        return None

# ============================================================================
# UI Components
# ============================================================================

def render_header():
    """Render the main header."""
    st.markdown("""
        <div class="main-header">
            <h1>🏥 Breast Cancer Detection System</h1>
            <p>AI-Powered Diagnosis Using Multiple Machine Learning Models</p>
        </div>
    """, unsafe_allow_html=True)

def render_api_status():
    """Render API connection status."""
    is_connected = check_api_health()
    if is_connected:
        st.sidebar.success("✅ Connected to Backend API")
    else:
        st.sidebar.error("❌ Backend API Not Running")
        st.sidebar.info("Please start the FastAPI backend:\n```\ncd server\npython app.py\n```")
    return is_connected

def render_feature_inputs() -> Dict:
    """Render input fields for all 30 features."""
    features = {}
    
    with st.expander("📊 Enter Patient Features", expanded=True):
        # Quick sample buttons
        st.markdown("### Quick Test Samples")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🟢 Load Benign Sample", use_container_width=True):
                st.session_state.sample_data = SAMPLE_BENIGN
                st.rerun()
        
        with col2:
            if st.button("🔴 Load Malignant Sample", use_container_width=True):
                st.session_state.sample_data = SAMPLE_MALIGNANT
                st.rerun()
        
        with col3:
            if st.button("🔄 Reset to Defaults", use_container_width=True):
                st.session_state.sample_data = None
                st.rerun()
        
        st.markdown("---")
        
        # Feature input sections
        for section, section_features in FEATURE_INFO.items():
            st.markdown(f"### {section}")
            cols = st.columns(2)
            
            for idx, (feature_name, info) in enumerate(section_features.items()):
                with cols[idx % 2]:
                    # Use sample data if available
                    if hasattr(st.session_state, 'sample_data') and st.session_state.sample_data:
                        default_value = st.session_state.sample_data.get(feature_name, info['default'])
                    else:
                        default_value = info['default']
                    
                    features[feature_name] = st.number_input(
                        f"{info['desc']}",
                        min_value=float(info['min']),
                        max_value=float(info['max']),
                        value=float(default_value),
                        step=(info['max'] - info['min']) / 100,
                        key=feature_name,
                        help=f"Range: {info['min']} - {info['max']}"
                    )
            
            st.markdown("---")
    
    return features

def render_prediction_result(result: Dict):
    """Render the prediction results in a beautiful format."""
    st.markdown("## 🔬 Prediction Results")
    
    # Individual model predictions
    st.markdown("### Model Predictions")
    
    models = [
        ("Logistic Regression", result['logistic_regression']),
        ("Random Forest", result['random_forest']),
        ("Decision Tree", result['decision_tree'])
    ]
    
    cols = st.columns(3)
    
    for idx, (model_name, pred) in enumerate(models):
        with cols[idx]:
            is_malignant = pred['prediction'] == 1
            diagnosis = pred['diagnosis']
            confidence = pred.get('confidence', 0)
            
            # Determine color based on prediction
            card_class = "malignant" if is_malignant else "benign"
            
            st.markdown(f"""
                <div class="prediction-card">
                    <h3 style="margin:0; color: #667eea;">{model_name}</h3>
                    <div class="{card_class}" style="margin-top: 1rem;">
                        {diagnosis}
                    </div>
                    <div class="confidence-container">
                        <p style="margin: 0.5rem 0; font-weight: 600;">Confidence: {confidence}%</p>
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width: {confidence}%;">
                                {confidence}%
                            </div>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
    
    # Consensus result
    st.markdown("### 🎯 Final Diagnosis (Consensus)")
    
    consensus = result['consensus']
    message = result['message']
    
    is_malignant_consensus = "Malignant" in consensus
    
    st.markdown(f"""
        <div class="consensus-card">
            <h2>{'⚠️ ' if is_malignant_consensus else '✅ '}{consensus}</h2>
            <p style="margin-top: 1rem; font-size: 1.1rem; opacity: 0.95;">{message}</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Visualization
    st.markdown("### 📊 Model Agreement Visualization")
    
    # Create comparison chart
    predictions_df = pd.DataFrame({
        'Model': ['Logistic Regression', 'Random Forest', 'Decision Tree'],
        'Prediction': [
            result['logistic_regression']['diagnosis'],
            result['random_forest']['diagnosis'],
            result['decision_tree']['diagnosis']
        ],
        'Confidence': [
            result['logistic_regression'].get('confidence', 0),
            result['random_forest'].get('confidence', 0),
            result['decision_tree'].get('confidence', 0)
        ]
    })
    
    # Color based on prediction
    predictions_df['Color'] = predictions_df['Prediction'].apply(
        lambda x: '#f5576c' if 'Malignant' in x else '#00f2fe'
    )
    
    fig = px.bar(
        predictions_df,
        x='Model',
        y='Confidence',
        color='Prediction',
        text='Confidence',
        title='Model Confidence Comparison',
        color_discrete_map={
            'Benign (Non-Cancerous)': '#00f2fe',
            'Malignant (Cancerous)': '#f5576c'
        }
    )
    
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig.update_layout(
        showlegend=True,
        height=400,
        font=dict(family='Inter', size=14),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Additional information
    with st.expander("ℹ️ Understanding the Results"):
        st.markdown("""
        **How to interpret these results:**
        
        - **Benign (Non-Cancerous)**: The tumor is not cancerous and is unlikely to spread.
        - **Malignant (Cancerous)**: The tumor is cancerous and may spread if not treated.
        
        **About the Models:**
        
        - **Logistic Regression**: A linear model that provides probability estimates.
        - **Random Forest**: An ensemble of decision trees that typically offers high accuracy.
        - **Decision Tree**: A single interpretable tree-based model.
        
        **Consensus**: The final diagnosis is determined by majority voting among the three models.
        
        ⚠️ **Important**: This is a predictive tool and should NOT replace professional medical diagnosis.
        Always consult with healthcare professionals for proper medical advice.
        """)

def render_info_sidebar():
    """Render informational sidebar."""
    st.sidebar.title("ℹ️ About")
    
    st.sidebar.markdown("""
    ### Breast Cancer Detection
    
    This application uses three machine learning models trained on the 
    **Wisconsin Breast Cancer Dataset** to predict whether a tumor is:
    
    - 🟢 **Benign** (Non-Cancerous)
    - 🔴 **Malignant** (Cancerous)
    
    ### Features
    
    The models analyze **30 features** derived from cell nucleus measurements:
    
    - **Mean values** (10 features)
    - **Standard errors** (10 features)
    - **Worst values** (10 features)
    
    ### How It Works
    
    1. Enter patient feature values
    2. Get predictions from 3 models
    3. Review consensus diagnosis
    4. Analyze confidence scores
    
    ### ⚠️ Disclaimer
    
    This tool is for **educational purposes only** and should not be used 
    as a substitute for professional medical diagnosis.
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔗 Quick Links")
    st.sidebar.markdown("[📚 API Documentation](http://localhost:8000/docs)")
    st.sidebar.markdown("[🔬 FastAPI Backend](http://localhost:8000)")

# ============================================================================
# Main Application
# ============================================================================

def main():
    """Main application entry point."""
    # Apply custom styling
    apply_custom_css()
    
    # Render header
    render_header()
    
    # Render sidebar info
    render_info_sidebar()
    
    # Check API status
    api_connected = render_api_status()
    
    if not api_connected:
        st.warning("⚠️ Please start the backend API server to use this application.")
        st.info("""
        **To start the backend:**
        1. Open a terminal
        2. Navigate to the server folder: `cd server`
        3. Run: `python app.py`
        4. Wait for the server to start
        5. Refresh this page
        """)
        return
    
    # Feature inputs
    features = render_feature_inputs()
    
    # Predict button
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        if st.button("🔬 Analyze & Predict", use_container_width=True, type="primary"):
            with st.spinner("🔄 Analyzing features and generating predictions..."):
                result = get_prediction_all_models(features)
                
                if result:
                    st.session_state.last_result = result
    
    # Display results if available
    if hasattr(st.session_state, 'last_result') and st.session_state.last_result:
        st.markdown("---")
        render_prediction_result(st.session_state.last_result)

if __name__ == "__main__":
    main()
