import streamlit as st
import numpy as np
import pandas as pd
import pickle

# load saved model
with open("churn_model.pkl", "rb") as f:
    model_data = pickle.load(f)

weights = model_data["weights"]
bias = model_data["bias"]
scaler = model_data["scaler"]

def sigmoid(z):
    z = np.clip(z, -250, 250)
    return 1 / (1 + np.exp(-z))

st.title("Customer Churn Predictor")
st.write("Enter customer details to estimate churn probability.")

# --- Collect all 32 features ---
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 1)
    monthly_charges = st.slider("Monthly Charges", 18.0, 120.0, 80.0)
    total_charges = st.number_input("Total Charges", 0.0, 9000.0, float(tenure * monthly_charges))
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])

with col2:
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
payment_method = st.selectbox("Payment Method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"
])
paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])

# Build feature array matching the 32 scaler features
input_dict = {
    "gender": 1 if gender == "Male" else 0,
    "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Contract_Month-to-month": 1 if contract == "Month-to-month" else 0,
    "Contract_One year": 1 if contract == "One year" else 0,
    "Contract_Two year": 1 if contract == "Two year" else 0,
    "PaymentMethod_Bank transfer (automatic)": 1 if payment_method == "Bank transfer (automatic)" else 0,
    "PaymentMethod_Credit card (automatic)": 1 if payment_method == "Credit card (automatic)" else 0,
    "PaymentMethod_Electronic check": 1 if payment_method == "Electronic check" else 0,
    "PaymentMethod_Mailed check": 1 if payment_method == "Mailed check" else 0,
    "Partner_Yes": 1 if partner == "Yes" else 0,
    "Dependents_Yes": 1 if dependents == "Yes" else 0,
    "PhoneService_Yes": 1 if phone_service == "Yes" else 0,
    "MultipleLines_No phone service": 1 if multiple_lines == "No phone service" else 0,
    "MultipleLines_Yes": 1 if multiple_lines == "Yes" else 0,
    "InternetService_Fiber optic": 1 if internet_service == "Fiber optic" else 0,
    "InternetService_No": 1 if internet_service == "No" else 0,
    "OnlineSecurity_No internet service": 1 if online_security == "No internet service" else 0,
    "OnlineSecurity_Yes": 1 if online_security == "Yes" else 0,
    "OnlineBackup_No internet service": 1 if online_backup == "No internet service" else 0,
    "OnlineBackup_Yes": 1 if online_backup == "Yes" else 0,
    "DeviceProtection_No internet service": 1 if device_protection == "No internet service" else 0,
    "DeviceProtection_Yes": 1 if device_protection == "Yes" else 0,
    "TechSupport_No internet service": 1 if tech_support == "No internet service" else 0,
    "TechSupport_Yes": 1 if tech_support == "Yes" else 0,
    "StreamingTV_No internet service": 1 if streaming_tv == "No internet service" else 0,
    "StreamingTV_Yes": 1 if streaming_tv == "Yes" else 0,
    "StreamingMovies_No internet service": 1 if streaming_movies == "No internet service" else 0,
    "StreamingMovies_Yes": 1 if streaming_movies == "Yes" else 0,
    "PaperlessBilling_Yes": 1 if paperless_billing == "Yes" else 0,
}

input_df = pd.DataFrame([input_dict])
input_scaled = scaler.transform(input_df)

z = np.dot(input_scaled, weights) + bias
prob = float(sigmoid(z)[0])

st.subheader("Prediction")
st.progress(min(prob, 1.0))
st.write(f"Churn Probability: **{prob:.2%}**")

if prob > 0.5:
    st.error("Customer likely to churn")
else:
    st.success("Customer likely to stay")

st.info("Tip: Short tenure + Fiber optic + Month-to-month contract + Electronic check = high churn risk.")
