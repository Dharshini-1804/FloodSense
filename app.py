
import streamlit as st
import pandas as pd
import joblib

# PAGE CONFIGURATION
st.set_page_config(
    page_title="FloodSense AI",
    page_icon="🌊",
    layout="wide"
)

# LOAD MODEL AND DATASET
@st.cache_resource
def load_resources():
    saved = joblib.load("models/floodsense_model.joblib")
    data = pd.read_csv("data/floodsense_combined.csv")
    return saved["model"], saved["features"], data

model, features, df = load_resources()

# HEADER
st.title("🌊 FloodSense AI")
st.subheader("AI-Powered Flood Severity Classification")

st.write(
    "Analyze rainfall and geographical characteristics "
    "to classify flood-event severity."
)

# PROJECT INFORMATION
st.info("""
### 🎯 What does FloodSense do?
FloodSense uses machine learning to classify flood events into
Flood or Severe Flood categories based on rainfall and catchment data.

### 👥 Who can use it?
- Disaster management researchers
- Environmental scientists
- Hydrology students and researchers
- Water resource planners
""")

st.warning(
    "Research prototype only. Not a live forecasting or emergency "
    "warning system. Always follow official flood alerts."
)

st.divider()

# HOW IT WORKS
st.header("How It Works")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 01 🌧️")
    st.write("Enter rainfall information")

with col2:
    st.markdown("### 02 📍")
    st.write("Select a monitoring gauge")

with col3:
    st.markdown("### 03 🤖")
    st.write("View predicted flood severity")

st.divider()

# MODEL PERFORMANCE
st.header("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", "63.32%")
col2.metric("Balanced Accuracy", "62.96%")
col3.metric("ROC-AUC", "0.693")

st.caption(
    "Evaluated on 31 unseen gauges using a gauge-based test split."
)

st.divider()

# GAUGE SELECTION
st.header("Flood Severity Analysis")

gauge_data = (
    df.drop_duplicates(subset="GaugeID")
    .set_index("GaugeID")
)

gauge_ids = sorted(gauge_data.index.astype(str).tolist())

selected_gauge = st.selectbox(
    "Select Monitoring Gauge",
    gauge_ids
)

st.caption(
    "Catchment characteristics are automatically loaded "
    "from the selected gauge."
)

# RAINFALL INPUT
st.subheader("🌧️ Rainfall Information")

st.caption(
    "Enter rainfall values for T1d to T10d using the dataset's units."
)

rainfall = {}

col1, col2 = st.columns(2)

for i in range(1, 11):
    with col1 if i % 2 == 1 else col2:
        rainfall[f"T{i}d"] = st.number_input(
            f"T{i}d",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key=f"rain_{i}"
        )

st.divider()

# PREDICTION
if st.button(
    "Analyze Flood Severity",
    type="primary",
    use_container_width=True
):

    if all(value == 0 for value in rainfall.values()):
        st.error("Please enter at least one rainfall value.")

    else:
        gauge_row = gauge_data.loc[selected_gauge]

        input_data = {}

        for feature in features:
            if feature in rainfall:
                input_data[feature] = rainfall[feature]
            else:
                input_data[feature] = gauge_row[feature]

        input_df = pd.DataFrame(
            [input_data],
            columns=features
        )

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        severe_index = list(model.classes_).index("Severe Flood")
        severe_probability = probabilities[severe_index] * 100

        st.divider()
        st.header("📊 Analysis Result")

        st.metric("Selected Gauge", selected_gauge)

        if prediction == "Severe Flood":
            st.error("⚠️ Model Classification: Severe Flood")
        else:
            st.success("Model Classification: Flood")

        st.metric(
            "Estimated Severe Flood Probability",
            f"{severe_probability:.2f}%"
        )

        probability_df = pd.DataFrame({
            "Flood Category": model.classes_,
            "Probability (%)": probabilities * 100
        })

        st.subheader("Prediction Breakdown")

        st.bar_chart(
            probability_df.set_index("Flood Category")
        )

        st.caption(
            "Probabilities are model estimates, not calibrated "
            "real-world risk levels or official warnings."
        )

# FOOTER
st.divider()

st.markdown("""
**FloodSense AI** | Built with Python, Scikit-learn and Streamlit

*An academic machine learning project for flood severity research.*
""")
