import streamlit as st
import pandas as pd
import joblib

saved = joblib.load("bankruptcy_model.pkl")

st.title("Corporate Bankruptcy Prediction")
file = st.file_uploader("Company data CSV upload pannunga", type="csv")

if file:
    data = pd.read_csv(file)
    data.columns = data.columns.str.strip().str.replace(r"[^A-Za-z0-9]+", "_", regex=True)
    missing = [c for c in saved["columns"] if c not in data.columns]
    if missing:
        st.error(f"{len(missing)} columns missing")
    else:
        prob = saved["model"].predict_proba(data[saved["columns"]])[:, 1]
        result = pd.DataFrame({
            "Risk score": prob.round(4),
            "Result": ["Bankruptcy risk" if p >= saved["threshold"] else "Safe" for p in prob]
        })
        st.dataframe(result)
