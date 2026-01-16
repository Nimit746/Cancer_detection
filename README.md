<div align="center">

# 🎗️ Breast Cancer Detection App

### Machine Learning-Powered Diagnostic Tool

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

</div>

---

## 📋 Overview

This Streamlit web application provides an interactive platform for breast cancer detection using machine learning algorithms. The app leverages three powerful classification models to predict whether a tumor is benign or malignant based on various diagnostic features.

## ✨ Features

- **Multiple ML Models**: Compare predictions from three different algorithms:
  - 🌳 **Decision Tree Classifier**
  - 🌲 **Random Forest Classifier**
  - 📊 **Logistic Regression**
- **Interactive Interface**: User-friendly Streamlit dashboard
- **Real-time Predictions**: Instant classification results
- **Model Comparison**: Evaluate performance across different algorithms
- **Visualization**: Clear presentation of results and model metrics

## 🛠️ Technologies Used

- **Python**: Core programming language
- **Streamlit**: Web application framework
- **scikit-learn**: Machine learning library
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **matplotlib/seaborn**: Data visualization

## 🚀 Getting Started

### Prerequisites

```bash
Python 3.7 or higher
pip package manager
```

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Nimit746/Cancer_detection.git
cd Cancer_detection
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Navigate to the server directory and run the Streamlit app:
```bash
cd server
streamlit run app.py
```

4. Open your browser and navigate to `http://localhost:8501`

## 📊 Machine Learning Models

### 1. Logistic Regression
A statistical model that uses a logistic function to model binary classification problems.

### 2. Decision Tree Classifier
A tree-structured classifier that makes decisions based on feature values.

### 3. Random Forest Classifier
An ensemble method that creates multiple decision trees and merges their predictions for improved accuracy.

## 📁 Project Structure

```
Cancer_detection/
│
├── server/
│   └── app.py            # Main Streamlit application
│
├── dataset/              # Dataset files
│
├── models/               # Trained ML models
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   └── random_forest.pkl
│
├── training/             # Model training scripts
│
├── requirements.txt      # Python dependencies
└── README.md            # Project documentation
```

## 🎯 How It Works

1. **Input**: Enter diagnostic features through the interactive interface
2. **Processing**: Data is preprocessed and fed to the three ML models
3. **Prediction**: Each model generates a classification (Benign/Malignant)
4. **Results**: View predictions with confidence scores and model comparisons

## 📈 Model Performance

The app displays performance metrics for each model including:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 👥 Contributors

<table align="center">
  <tr>
    <td align="center">
      <a href="https://github.com/Nimit746">
        <img src="https://github.com/Nimit746.png" width="100px;" alt="Nimit Gupta"/><br />
        <sub><b>Nimit Gupta</b></sub>
      </a><br />
      <a href="mailto:guptanimit062@gmail.com">📧 Email</a><br />
      <a href="https://www.linkedin.com/in/nimitgupta05/">💼 LinkedIn</a>
    </td>
    <td align="center">
      <a href="https://github.com/sanju234-san">
        <img src="https://github.com/sanju234-san.png" width="100px;" alt="Sanjeevni Dhir"/><br />
        <sub><b>Sanjeevni Dhir</b></sub>
      </a><br />
      <a href="mailto:sanjeevnidhir05@gmail.com">📧 Email</a><br />
      <a href="https://www.linkedin.com/in/sanjeevnidhir">💼 LinkedIn</a>
    </td>
  </tr>
</table>

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/Nimit746/Cancer_detection/issues).

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## ⚠️ Disclaimer

This application is for educational and research purposes only. It should not be used as a substitute for professional medical diagnosis. Always consult with qualified healthcare professionals for medical advice.

## 📞 Contact

For questions or feedback, please reach out to the contributors:

- **Nimit Gupta**: guptanimit062@gmail.com
- **Sanjeevni Dhir**: sanjeevnidhir05@gmail.com

---

<div align="center">

**Made with ❤️ by Nimit Gupta & Sanjeevni Dhir**

⭐ Star this repository if you found it helpful!

</div>
