"""
Multi-Modal Cancer Detection Classification
A sophisticated Streamlit application for cancer prediction using ML models
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Page Configuration
st.set_page_config(
    page_title="Cancer Detection AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium styling
st.markdown("""
<style>
    .main-title {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d4ff, #7c3aed, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #94a3b8;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    .result-benign {
        background: linear-gradient(145deg, rgba(16, 185, 129, 0.2), rgba(5, 150, 105, 0.1));
        border: 2px solid #10b981;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }
    
    .result-malignant {
        background: linear-gradient(145deg, rgba(239, 68, 68, 0.2), rgba(185, 28, 28, 0.1));
        border: 2px solid #ef4444;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #7c3aed, #06b6d4);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        width: 100%;
    }
    
    .feature-card {
        background: rgba(30, 41, 59, 0.6);
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #7c3aed;
    }
</style>
""", unsafe_allow_html=True)

# Define paths - relative to this file location
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "server" / "models"
DATA_DIR = BASE_DIR / "server" / "dataset"

# Feature names for breast cancer dataset
FEATURE_NAMES = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
    'compactness_mean', 'concavity_mean', 'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
    'compactness_se', 'concavity_se', 'concave_points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst',
    'compactness_worst', 'concavity_worst', 'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

# Default values for features
DEFAULT_VALUES = {
    'radius_mean': 14.13, 'texture_mean': 19.29, 'perimeter_mean': 91.97, 'area_mean': 654.89,
    'smoothness_mean': 0.096, 'compactness_mean': 0.104, 'concavity_mean': 0.089, 'concave_points_mean': 0.049,
    'symmetry_mean': 0.181, 'fractal_dimension_mean': 0.063,
    'radius_se': 0.405, 'texture_se': 1.216, 'perimeter_se': 2.866, 'area_se': 40.34,
    'smoothness_se': 0.007, 'compactness_se': 0.025, 'concavity_se': 0.032, 'concave_points_se': 0.012,
    'symmetry_se': 0.021, 'fractal_dimension_se': 0.004,
    'radius_worst': 16.27, 'texture_worst': 25.68, 'perimeter_worst': 107.26, 'area_worst': 880.58,
    'smoothness_worst': 0.132, 'compactness_worst': 0.254, 'concavity_worst': 0.272, 'concave_points_worst': 0.115,
    'symmetry_worst': 0.290, 'fractal_dimension_worst': 0.084
}

@st.cache_resource
def load_models():
    """Load all trained models"""
    models = {}
    model_files = {
        'Logistic Regression': 'logistic.pkl',
        'Random Forest': 'random_forest.pkl',
        'Decision Tree': 'decision_tree.pkl'
    }
    
    for name, filename in model_files.items():
        model_path = MODEL_DIR / filename
        if model_path.exists():
            models[name] = joblib.load(model_path)
    
    return models

@st.cache_data
def load_sample_data():
    """Load sample data for reference"""
    data_path = DATA_DIR / "training_data.csv"
    if data_path.exists():
        return pd.read_csv(data_path)
    return None

def create_gauge_chart(probability, title):
    """Create a gauge chart for prediction probability"""
    color = '#10b981' if probability < 0.5 else '#ef4444'
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 16, 'color': '#94a3b8'}},
        number={'suffix': '%', 'font': {'color': '#ffffff'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94a3b8"},
            'bar': {'color': color},
            'bgcolor': "rgba(30, 41, 59, 0.8)",
            'borderwidth': 2,
            'bordercolor': "#4a5568",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(16, 185, 129, 0.3)'},
                {'range': [50, 100], 'color': 'rgba(239, 68, 68, 0.3)'}
            ],
            'threshold': {
                'line': {'color': "#f472b6", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': "#94a3b8"})
    return fig

def create_radar_chart(features, values):
    """Create a radar chart for feature visualization"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=features,
        fill='toself',
        name='Features',
        line_color='#7c3aed',
        fillcolor='rgba(124, 58, 237, 0.3)'
    ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, max(values) * 1.2]), bgcolor='rgba(0,0,0,0)'),
        showlegend=False,
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#94a3b8')
    )
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-title">🔬 Cancer Detection AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Multi-Modal Classification using Machine Learning</p>', unsafe_allow_html=True)
    
    # Load models
    models = load_models()
    sample_data = load_sample_data()
    
    if not models:
        st.error("❌ No models found. Please ensure models exist in `server/models/` directory.")
        st.info("Expected files: `logistic.pkl`, `random_forest.pkl`, `decision_tree.pkl`")
        return
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🎛️ Configuration")
        st.markdown("---")
        
        selected_model = st.selectbox("Select Model", options=list(models.keys()), index=1)
        
        st.markdown("---")
        input_mode = st.radio("Input Mode", ["📝 Manual Entry", "📁 Upload CSV", "🎲 Random Sample"])
        
        st.markdown("---")
        st.markdown("### 📊 Model Info")
        
        model_info = {
            "Random Forest": "🌲 Ensemble of 200 decision trees with max depth 10.",
            "Decision Tree": "🌳 Single tree with Gini criterion, max depth 10.",
            "Logistic Regression": "📈 Linear classifier with liblinear solver."
        }
        st.info(model_info.get(selected_model, ""))
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📈 Data Visualization", "ℹ️ About"])
    
    with tab1:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("### 📋 Enter Cell Features")
            feature_values = {}
            
            if "📝 Manual Entry" in input_mode:
                with st.expander("📏 Mean Features", expanded=True):
                    cols = st.columns(5)
                    for i, feature in enumerate(FEATURE_NAMES[:10]):
                        with cols[i % 5]:
                            display_name = feature.replace('_mean', '').replace('_', ' ').title()
                            feature_values[feature] = st.number_input(display_name, value=DEFAULT_VALUES[feature], format="%.4f", key=feature)
                
                with st.expander("📐 Standard Error Features"):
                    cols = st.columns(5)
                    for i, feature in enumerate(FEATURE_NAMES[10:20]):
                        with cols[i % 5]:
                            display_name = feature.replace('_se', '').replace('_', ' ').title()
                            feature_values[feature] = st.number_input(display_name, value=DEFAULT_VALUES[feature], format="%.4f", key=feature)
                
                with st.expander("📊 Worst Features"):
                    cols = st.columns(5)
                    for i, feature in enumerate(FEATURE_NAMES[20:30]):
                        with cols[i % 5]:
                            display_name = feature.replace('_worst', '').replace('_', ' ').title()
                            feature_values[feature] = st.number_input(display_name, value=DEFAULT_VALUES[feature], format="%.4f", key=feature)
            
            elif "📁 Upload CSV" in input_mode:
                uploaded_file = st.file_uploader("Upload CSV file with features", type=['csv'])
                if uploaded_file:
                    df = pd.read_csv(uploaded_file)
                    st.dataframe(df.head(), use_container_width=True)
                    if len(df.columns) >= 30:
                        feature_values = dict(zip(FEATURE_NAMES, df.iloc[0, :30].values))
                    else:
                        st.error("CSV must have at least 30 feature columns")
                        return
                else:
                    st.info("📤 Please upload a CSV file with the required features")
                    return
            
            else:  # Random Sample
                if sample_data is not None:
                    if st.button("🎲 Generate Random Sample"):
                        st.session_state['random_sample'] = sample_data.sample(1).iloc[0]
                    
                    if 'random_sample' in st.session_state:
                        random_row = st.session_state['random_sample']
                        for feature in FEATURE_NAMES:
                            if feature in random_row.index:
                                feature_values[feature] = random_row[feature]
                        
                        diagnosis = 'Malignant' if random_row.get('diagnosis', 0) == 1 else 'Benign'
                        st.success(f"Loaded sample with actual diagnosis: **{diagnosis}**")
                else:
                    st.warning("Sample data not found")
                    return
            
            st.markdown("---")
            if st.button("🔬 Run Prediction", type="primary"):
                if len(feature_values) == 30:
                    input_data = np.array([feature_values[f] for f in FEATURE_NAMES]).reshape(1, -1)
                    model = models[selected_model]
                    prediction = model.predict(input_data)[0]
                    
                    try:
                        probability = model.predict_proba(input_data)[0]
                        prob_malignant = probability[1] if len(probability) > 1 else probability[0]
                    except:
                        prob_malignant = float(prediction)
                    
                    st.session_state['prediction'] = prediction
                    st.session_state['probability'] = prob_malignant
                    st.session_state['features'] = feature_values
        
        with col2:
            st.markdown("### 🎯 Prediction Results")
            
            if 'prediction' in st.session_state:
                prediction = st.session_state['prediction']
                probability = st.session_state['probability']
                
                if prediction == 0:
                    st.markdown("""
                    <div class="result-benign">
                        <h2 style="color: #10b981; margin: 0;">✅ BENIGN</h2>
                        <p style="color: #6ee7b7; margin-top: 1rem;">No cancer detected</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="result-malignant">
                        <h2 style="color: #ef4444; margin: 0;">⚠️ MALIGNANT</h2>
                        <p style="color: #fca5a5; margin-top: 1rem;">Cancer detected - Consult a specialist</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                fig = create_gauge_chart(probability, "Malignancy Probability")
                st.plotly_chart(fig, use_container_width=True)
                
                if 'features' in st.session_state:
                    st.markdown("### 📊 Feature Profile")
                    features = st.session_state['features']
                    mean_features = FEATURE_NAMES[:10]
                    values = [features[f] for f in mean_features]
                    display_names = [f.replace('_mean', '').title() for f in mean_features]
                    fig = create_radar_chart(display_names, values)
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("👈 Enter features and click 'Run Prediction' to see results")
    
    with tab2:
        st.markdown("### 📈 Data Distribution Analysis")
        
        if sample_data is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                diagnosis_counts = sample_data['diagnosis'].value_counts()
                fig = px.pie(
                    values=diagnosis_counts.values,
                    names=['Benign', 'Malignant'] if 0 in diagnosis_counts.index else ['Malignant', 'Benign'],
                    title='Diagnosis Distribution',
                    color_discrete_sequence=['#10b981', '#ef4444'],
                    hole=0.4
                )
                fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8'))
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                available_features = [f for f in FEATURE_NAMES if f in sample_data.columns]
                selected_feature = st.selectbox("Select Feature for Distribution", options=available_features)
                
                fig = px.histogram(
                    sample_data, x=selected_feature, color='diagnosis', marginal='box',
                    title=f'Distribution of {selected_feature}',
                    color_discrete_map={0: '#10b981', 1: '#ef4444'}
                )
                fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8'))
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### 🔥 Feature Correlation Heatmap")
            numeric_cols = [col for col in sample_data.columns if col in FEATURE_NAMES[:11]]
            if numeric_cols:
                corr_matrix = sample_data[numeric_cols].corr()
                fig = px.imshow(corr_matrix, color_continuous_scale='RdBu_r', title='Feature Correlations')
                fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8'))
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Sample data not available for visualization")
    
    with tab3:
        st.markdown("### ℹ️ About This Application")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            #### 🎯 Purpose
            This application uses machine learning models to classify breast cell samples 
            as benign or malignant based on various cell nucleus features.
            
            #### 🔬 Features Used
            30 features computed from digitized images of fine needle aspirate (FNA) of breast mass, 
            describing characteristics of cell nuclei.
            
            #### 🤖 Models Available
            - **Logistic Regression** - Linear classifier
            - **Random Forest** - Ensemble of 200 trees
            - **Decision Tree** - Single tree classifier
            """)
        
        with col2:
            st.markdown("""
            #### 📊 Feature Categories
            - **Mean:** Average value of features
            - **SE:** Standard error of features
            - **Worst:** Largest (worst) values
            
            #### ⚠️ Disclaimer
            This tool is for educational purposes only and should not be used as a 
            substitute for professional medical diagnosis.
            
            #### 📁 Input Modes
            - **Manual Entry** - Enter values manually
            - **CSV Upload** - Upload feature data
            - **Random Sample** - Test with training data
            """)
        
        st.markdown("---")
        st.markdown("<p style='text-align: center; color: #64748b;'>Built with ❤️ using Streamlit | Cancer Detection AI v1.0</p>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
