# loan-eligibility-predictor
# Intelligent Loan Eligibility & Credit Risk Prediction System

A supervised machine learning capstone project that predicts loan eligibility based on applicant financial and demographic details, complete with an interactive Streamlit web app.

## Project Workflow
1. **Data Cleaning & Imputation:** Retained all 614 records by imputing missing categorical values with the mode and numerical values with the median, and fixed categorical encoding (including `Semiurban` in `Property_Area`).
2. **Feature Engineering:** Created a `Total_Income` feature combining applicant and co-applicant income, then scaled features using `StandardScaler` after splitting (80/20 stratified train-test split).
3. **Model Comparison:** Trained and evaluated Logistic Regression, Decision Tree, Random Forest, and linear SVM using accuracy, precision, recall, F1-score, and confusion matrices.
4. **Deployment:** Saved the best-performing model (`loan_model.pkl`) and scaler (`scaler.pkl`) for real-time predictions via a Streamlit interface (`app.py`).

## Files Included
* `W2D2; Loan_Status_Prediction_Model.ipynb` — Full data preprocessing, EDA, modeling, and evaluation notebook
* `train_u6lujuX_CVtuZ9i (1).csv` — Loan application dataset (614 rows)
* `loan_model.pkl` & `scaler.pkl` — Saved trained model and feature scaler
* `app.py` — Streamlit web application

## How to Run the App
```bash
pip install streamlit

https://loan-eligibility-predictor-6gzndkn8jdwrxbtukpb9ym.streamlit.app/

 pandas numpy scikit-learn joblib
streamlit run app.py
