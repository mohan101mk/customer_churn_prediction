import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Page Configuration for a clean, professional layout
st.set_page_config(
    page_title="Customer Churn Analytics",
    layout="wide"
)

# 2. Load the Saved Artifacts securely
@st.cache_resource
def load_artifacts():
    model = joblib.load('churn_rf_model.joblib')
    scaler = joblib.load('churn_scaler.joblib')
    return model, scaler

try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error("Please place 'churn_rf_model.joblib' and 'churn_scaler.joblib' in this directory.")
    st.stop()

# 3. Application Header
st.title("Customer Churn Prediction Dashboard")
st.markdown("An industrial-standard interface for evaluating real-time telecom subscriber retention risk.")
st.write("---")

# 4. Feature Input Controls (The Recruiter Shortcuts)
st.subheader("Customer Profile Simulation")

# Columns for structuring input fields
col1, col2, col3 = st.columns(3)

with col1:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    tenure = st.slider("Tenure (Months)", min_value=1, max_value=72, value=12)
    monthly_charges = st.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=65.0)

with col2:
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])

with col3:
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    dependents = st.selectbox("Has Dependents", ["Yes", "No"])
    total_charges_est = tenure * monthly_charges  # Simple approximation for UX

# 5. Preprocessing Pipeline (Must match the training steps exactly)
if st.button("Predict Churn Risk", type="primary"):
    
    # Reconstruct the feature schema exactly how the model expects it
    input_data = {
        'gender': 0, 'SeniorCitizen': 0, 'Partner': 0, 'Dependents': 1 if dependents == "Yes" else 0,
        'tenure': tenure, 'PhoneService': 1, 'PaperlessBilling': 1 if paperless_billing == "Yes" else 0,
        'MonthlyCharges': monthly_charges, 'TotalCharges': total_charges_est,
        
        # One-hot encoded assumptions matching drop_first=True
        'MultipleLines_No phone service': 0, 'MultipleLines_Yes': 0,
        'InternetService_Fiber optic': 1 if internet_service == "Fiber optic" else 0,
        'InternetService_No': 1 if internet_service == "No" else 0,
        'OnlineSecurity_No internet service': 0, 'OnlineSecurity_Yes': 0,
        'OnlineBackup_No internet service': 0, 'OnlineBackup_Yes': 0,
        'DeviceProtection_No internet service': 0, 'DeviceProtection_Yes': 0,
        'TechSupport_No internet service': 1 if tech_support == "No internet service" else 0,
        'TechSupport_Yes': 1 if tech_support == "Yes" else 0,
        'StreamingTV_No internet service': 0, 'StreamingTV_Yes': 0,
        'StreamingMovies_No internet service': 0, 'StreamingMovies_Yes': 0,
        'Contract_One year': 1 if contract == "One year" else 0,
        'Contract_Two year': 1 if contract == "Two year" else 0,
        'PaymentMethod_Credit card (automatic)': 1 if payment_method == "Credit card (automatic)" else 0,
        'PaymentMethod_Electronic check': 1 if payment_method == "Electronic check" else 0,
        'PaymentMethod_Mailed check': 1 if payment_method == "Mailed check" else 0
    }
    
    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Enforce column order to match training feature set exactly
    # Note: Replace with your actual training column order if it varies
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    input_df[num_cols] = scaler.transform(input_df[num_cols])
    
    # 6. Inference
    prediction_proba = model.predict_proba(input_df)[0][1]
    prediction = model.predict(input_df)[0]
    
    # 7. Display Results visually
    st.write("---")
    st.subheader("Prediction Verdict")
    
    metric_col1, metric_col2 = st.columns(2)
    
    with metric_col1:
        if prediction == 1:
            st.error(f"🔴 HIGH RISK OF CHURN ({prediction_proba:.1%})")
        else:
            st.success(f"🟢 LOW RISK / LOYAL CUSTOMER ({1 - prediction_proba:.1%})")
            
    with metric_col2:
        # Business logic contextual explanation
        if contract == "Month-to-month" and prediction == 1:
            st.info("💡 Insight: The short-term contract structure is heavily driving this risk profile.")
        elif tenure < 6 and prediction == 1:
            st.info("💡 Insight: Early-stage relationship risk detected. Focus on initial onboarding.")
