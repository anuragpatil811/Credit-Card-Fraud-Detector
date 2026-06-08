import streamlit as st
import pandas as pd
import pickle

# Load model
model = pickle.load(open("fraud_model.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")

st.markdown("""
Upload a CSV file containing credit card transactions.

The system will predict whether each transaction is:

- ✅ Legit Transaction
- 🚨 Fraudulent Transaction
""")

uploaded_file = st.file_uploader(
    "Upload Transaction File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data")
        st.dataframe(df.head())

        # Validate columns
        missing_cols = [
            col for col in features
            if col not in df.columns
        ]

        if len(missing_cols) > 0:
            st.error(
                f"Missing columns: {missing_cols}"
            )

        else:

            X = df[features]

            predictions = model.predict(X)
            probabilities = model.predict_proba(X)

            df["Prediction"] = predictions

            df["Prediction"] = df["Prediction"].map({
                0: "Legit",
                1: "Fraud"
            })

            df["Fraud Probability (%)"] = (
                probabilities[:,1] * 100
            ).round(2)

            st.subheader("Prediction Results")

            st.dataframe(df)

            fraud_count = (predictions == 1).sum()
            legit_count = (predictions == 0).sum()

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "🚨 Fraud Transactions",
                    fraud_count
                )

            with col2:
                st.metric(
                    "✅ Legit Transactions",
                    legit_count
                )

            csv = df.to_csv(index=False)

            st.download_button(
                label="📥 Download Results",
                data=csv,
                file_name="fraud_predictions.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(f"Error: {e}")