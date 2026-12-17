import streamlit as st
import numpy as np
import joblib

# Load the saved model and scaler
model = joblib.load("loan_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Loan Eligibility Predictor", page_icon="🏦")
st.title("Loan Eligibility & Credit Risk Predictor")
st.write("Enter applicant details below to predict loan approval status.")

# Input fields matching your exact feature order
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", [0, 1, 2, 3])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["No", "Yes"])
applicant_income = st.number_input("Applicant Income", min_value=0, value=5000)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=0)
loan_amount = st.number_input("Loan Amount (in thousands)", min_value=1, value=120)
loan_amount_term = st.number_input("Loan Amount Term (in days)", min_value=12, value=360)
credit_history = st.selectbox("Credit History (1 = Good, 0 = Bad)", [1, 0])
property_area = st.selectbox("Property Area", ["Rural", "Semiurban", "Urban"])

if st.button("Predict Loan Eligibility"):
    # Encode inputs to match your notebook's mapping
    gender_val = 1 if gender == "Male" else 0
    married_val = 1 if married == "Yes" else 0
    education_val = 1 if education == "Graduate" else 0
    self_employed_val = 1 if self_employed == "Yes" else 0
    area_map = {"Rural": 0, "Semiurban": 1, "Urban": 2}
    property_area_val = area_map[property_area]
    total_income = applicant_income + coapplicant_income

    # Arrange features in the EXACT same order as X in your notebook
    features = np.array([[
        gender_val, married_val, dependents, education_val,
        self_employed_val, applicant_income, coapplicant_income,
        loan_amount, loan_amount_term, credit_history,
        property_area_val, total_income
    ]])

    # Scale and predict
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]

    if prediction == 1:
        st.success("✅ **Approved:** This applicant is likely eligible for the loan.")
    else:
        st.error("❌ **Rejected:** This applicant presents a higher credit risk.")