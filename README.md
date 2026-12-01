
# 🌊 FloodSense AI

### Machine Learning-Based Flood Severity Classification

FloodSense AI is a machine learning research prototype that classifies recorded flood events into **Flood** and **Severe Flood** categories using rainfall data and geographical catchment characteristics.

## 🎯 Project Objective

To explore how rainfall patterns and catchment characteristics can help classify flood-event severity using machine learning.

## 👥 Intended Users

- Disaster management researchers
- Environmental scientists
- Hydrology students and researchers
- Water resource planners

## ✨ Features

- Monitoring gauge selection
- Rainfall input for T1d to T10d
- Automatic catchment characteristic selection
- Flood severity classification
- Estimated severe flood probability
- Prediction probability chart

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib

## 🧠 Machine Learning

**Algorithm:** Random Forest Classifier

**Target Classes:**
- Flood
- Severe Flood

**Evaluation Method:** Gauge-based train-test split to evaluate performance on unseen monitoring gauges.

## 📊 Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 63.32% |
| Balanced Accuracy | 62.96% |
| ROC-AUC | 0.693 |
| Severe Flood Recall | 62% |

## 📁 Project Structure

```text
FloodSense/
├── data/
├── models/
│   └── floodsense_model.joblib
├── app.py
├── train.py
├── baseline.py
├── rainfall_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Run Locally

1. Clone the repository:

```bash
git clone https://github.com/Dharshini-1804/FloodSense.git
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
streamlit run app.py
```

## ⚠️ Limitations

- This is an academic research prototype.
- It classifies flood-event severity; it does not predict future flood occurrence.
- It does not provide live weather data or emergency alerts.
- Model probabilities are not calibrated real-world risk estimates.
- Predictions should not replace official flood warnings.

## 👩‍💻 Developer

**Dharshini P J**

B.Tech Artificial Intelligence and Data Science

Velammal Engineering College

GitHub: [Dharshini-1804](https://github.com/Dharshini-1804)

---

*Developed as a machine learning project for flood severity research.*

## 📚 Dataset and Attribution

This project uses the INDOFLOODS dataset developed by
Sai Kiran Kuntla and Manabendra Saharia, IIT Delhi.

Original dataset:
https://doi.org/10.5281/zenodo.14584654

Research paper:
Kuntla, S. K., & Saharia, M. (2025).
INDOFLOODS: A Comprehensive Database for Flood Events
in India Enhanced with Catchment Attributes.
Bulletin of the American Meteorological Society,
106(2), E333–E343.

https://doi.org/10.1175/BAMS-D-24-0008.1

Dataset licence: Creative Commons Attribution 4.0 International (CC BY 4.0).

FloodSense is an independent machine learning project.
The analysis, model and conclusions are our own.
