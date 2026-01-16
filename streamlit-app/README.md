# 🏥 Breast Cancer Detection - Streamlit Frontend

A modern, user-friendly Streamlit web interface for breast cancer prediction using multiple machine learning models.

## ✨ Features

- **Modern UI Design**: Beautiful gradient-based interface with smooth animations
- **Multiple ML Models**: Compare predictions from 3 different models:
  - Logistic Regression
  - Random Forest
  - Decision Tree
- **Interactive Visualizations**: Dynamic charts showing model confidence and agreement
- **Sample Data**: Quick-load benign and malignant sample data for testing
- **Real-time Predictions**: Instant results from the FastAPI backend
- **Consensus Diagnosis**: Majority voting across all models for final diagnosis

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- FastAPI backend running (see `server` folder)

### Installation

1. **Navigate to the streamlit-app folder:**
   ```bash
   cd streamlit-app
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure the backend is running:**
   ```bash
   # In a separate terminal
   cd ../server
   python app.py
   ```

4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser** at `http://localhost:8501`

## 📊 How to Use

1. **Check Connection**: Verify the backend API is connected (green checkmark in sidebar)

2. **Enter Features**: 
   - Manually input all 30 feature values, OR
   - Use quick sample buttons to load pre-configured data

3. **Analyze**: Click "🔬 Analyze & Predict" to get predictions

4. **Review Results**:
   - Individual model predictions with confidence scores
   - Consensus diagnosis based on majority voting
   - Visual comparison chart of model agreement

## 🎨 UI Components

- **Header**: Gradient header with app title
- **Sidebar**: API status, app information, and quick links
- **Feature Input**: Organized sections for all 30 features
- **Results Display**: 
  - Individual model cards with confidence bars
  - Consensus card with final diagnosis
  - Interactive Plotly chart for comparison

## ⚙️ Configuration

The app connects to the FastAPI backend at `http://localhost:8000` by default.

To change the API URL, modify the `API_BASE_URL` variable in `app.py`:

```python
API_BASE_URL = "http://your-backend-url:port"
```

## 📝 Features Overview

### 30 Input Features

The app accepts 30 numerical features grouped into:

1. **Mean Features (10)**: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension
2. **Standard Error Features (10)**: SE of the above features
3. **Worst Features (10)**: Worst (largest) values of the above features

### Sample Data

Two pre-configured sample datasets are included:
- **Benign Sample**: Typical non-cancerous tumor features
- **Malignant Sample**: Typical cancerous tumor features

## 🔒 Disclaimer

⚠️ **Important**: This application is for **educational and demonstration purposes only**. 

It should NOT be used as a substitute for professional medical diagnosis or treatment. Always consult qualified healthcare professionals for medical advice.

## 🛠️ Technology Stack

- **Frontend**: Streamlit
- **Visualization**: Plotly Express
- **Data Processing**: Pandas, NumPy
- **HTTP Client**: Requests
- **Styling**: Custom CSS with gradient themes

## 📚 Additional Resources

- [Streamlit Documentation](https://docs.streamlit.io/)
- [FastAPI Backend Docs](http://localhost:8000/docs)
- [Wisconsin Breast Cancer Dataset](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))

## 🤝 Contributing

This is a demonstration project. Feel free to fork and modify for your own use cases.

## 📄 License

MIT License - feel free to use this project for educational purposes.

---

Made with ❤️ using Streamlit and FastAPI
