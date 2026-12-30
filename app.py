from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Bankruptcy Risk Analyzer", page_icon="🏦", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(HERE / "bankruptcy_model.pkl")


saved = load_model()

st.sidebar.title("🏦 Risk Analyzer")
page = st.sidebar.radio("Menu", ["Home", "Predict", "About"])
st.sidebar.caption("Early warning tool. Final decision eduppadharku mattum idhai nambaadheenga.")

if page == "Home":
    st.title("Corporate Bankruptcy Prediction")
    st.write("Upload company financial data and find which companies need a closer review.")
    a, b, c = st.columns(3)
    a.metric("Recall on test data", "81.8%", help="36 of 44 bankrupt companies found")
    b.metric("Precision on test data", "28.3%", help="36 of 127 warnings were correct")
    c.metric("Test companies", "1,364")
    st.subheader("How to use")
    st.markdown("1. Open **Predict** in the sidebar.\n2. Upload a CSV file.\n3. Check the results and download the report.")

elif page == "Predict":
    st.title("Predict bankruptcy risk")
    sample = HERE / "sample.csv"
    if sample.exists():
        st.download_button("Download sample CSV", sample.read_bytes(), "sample.csv")
    file = st.file_uploader("Upload company data (CSV)", type="csv")

    if file is None:
        st.info("Upload a CSV file to see results.")
        st.stop()

    data = pd.read_csv(file)
    data.columns = data.columns.str.strip().str.replace(r"[^A-Za-z0-9]+", "_", regex=True)
    missing = [c for c in saved["columns"] if c not in data.columns]
    if missing:
        st.error(f"{len(missing)} columns are missing, for example: {', '.join(missing[:3])}")
        st.stop()
    if data.empty:
        st.error("The file has no rows. Upload a file with company data.")
        st.stop()

    try:
        score = saved["model"].predict_proba(data[saved["columns"]])[:, 1]
    except ValueError:
        st.error("Some values are not numbers. Fix them and upload again.")
        st.stop()

    result = pd.DataFrame({"Company": range(1, len(data) + 1), "Risk score": score})
    result["Result"] = ["At risk" if s >= saved["threshold"] else "Safe" for s in score]
    at_risk = int((result["Result"] == "At risk").sum())

    a, b, c = st.columns(3)
    a.metric("Companies checked", len(result))
    b.metric("At risk", at_risk)
    c.metric("Safe", len(result) - at_risk)

    st.bar_chart(result["Result"].value_counts())
    st.subheader("Results, highest risk first")
    st.dataframe(result.sort_values("Risk score", ascending=False), hide_index=True)
    st.caption(f"A company is marked at risk when its score is {saved['threshold']:.4f} or higher.")
    st.download_button("Download report", result.to_csv(index=False), "risk_report.csv")

else:
    st.title("About this project")
    st.markdown(
        "- **Data:** Taiwanese Bankruptcy Prediction dataset (UCI), 6,819 companies, 95 features\n"
        "- **Models compared:** LightGBM and XGBoost\n"
        "- **Selected model:** LightGBM, with a tuned threshold\n"
        "- **Limitation:** many warnings are false alarms, and the data is only from Taiwan"
    )
