import io
import pandas as pd
import streamlit as st

st.title("📤 Upload & Profile")
st.write("Load a CSV of transactions. For testing, you can use the Kaggle Credit Card Fraud dataset (creditcard.csv).")

uploaded = st.file_uploader("Upload CSV", type=["csv"])

@st.cache_data(show_spinner=False)
def profile_df(file_bytes: bytes, sample_n: int = 10000):
    df = pd.read_csv(io.BytesIO(file_bytes))
    df_sample = df.sample(sample_n, random_state=42) if len(df) > sample_n else df.copy()
    numeric_cols = df_sample.select_dtypes(include="number").columns.tolist()
    summary = df_sample.describe(include="all").T
    return df, df_sample, numeric_cols, summary

if uploaded:
    df, df_sample, numeric_cols, summary = profile_df(uploaded.getvalue())

    # ✅ Share to other pages
    st.session_state["YCIFT_DF"] = df
    st.session_state["YCIFT_FILENAME"] = uploaded.name

    # Try to auto-detect a label column
    if "Class" in df.columns:
        st.session_state["label_column"] = "Class"
        st.session_state["positive_class"] = 1
        st.success("Detected label column: **Class** (positive class = 1)")
    elif "TARGET" in df.columns:
        st.session_state["label_column"] = "TARGET"
        st.session_state["positive_class"] = 1
        st.success("Detected label column: **TARGET** (positive class = 1)")

    st.success(f"Loaded **{len(df):,}** rows • **{len(df.columns)}** columns")
    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns([2, 3], gap="large")
    with col1:
        st.subheader("Numeric Columns")
        st.write(numeric_cols if numeric_cols else "None detected")
        st.subheader("Nulls (%)")
        st.write((df_sample.isna().mean() * 100).round(2)
                 .sort_values(ascending=False)
                 .to_frame("null_pct"))
    with col2:
        st.subheader("Quick Summary (sample)")
        st.dataframe(summary, use_container_width=True)

    st.caption("This page is for sanity checks. Next, go to **Train & Compare**.")
else:
    st.info("Upload a CSV to begin.")
