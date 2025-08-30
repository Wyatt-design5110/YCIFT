import io
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="YCIFT • Flagged Transactions", page_icon="🚩", layout="wide")
st.title("🚩 Flagged Transactions & Explanations")

state = st.session_state.get("YCIFT_STATE")
if state is None:
    st.info("No results found yet. Please run **Train & Compare** first so I can show flagged rows.")
    st.stop()

# Unpack cached items
df_index = state["df_index"]
y_test = np.array(state["y_test"])
probas_dict = state.get("probas", {})
best_mode = state.get("best_mode", "Baseline (no rebalance)")
default_thr = float(state.get("default_thr", 0.5))
models = state.get("models", {})

# Prepare full_df: reuse from Upload page or fallback to uploader
st.subheader("1) Data for flagged rows")
if "YCIFT_DF" in st.session_state:
    full_df = st.session_state["YCIFT_DF"]
    st.success(f"Using dataset from Upload page: {st.session_state.get('YCIFT_FILENAME','(unknown)')}")
else:
    uploaded = st.file_uploader("Upload the same CSV used on Train & Compare", type=["csv"], key="flagged_upload")
    @st.cache_data(show_spinner=False)
    def _load_df(b: bytes) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(b))
    if not uploaded:
        st.info("Upload the CSV to view the flagged rows with full context.")
        st.stop()
    full_df = _load_df(uploaded.getvalue())

# Choose which probability vector to use
st.subheader("2) Pick model output to review")
available_modes = list(probas_dict.keys())
if not available_modes:
    st.error("No probability outputs cached. Re-run Train & Compare, then return here.")
    st.stop()

mode_default = next((i for i, m in enumerate(available_modes) if best_mode in m), 0)
mode_choice = st.selectbox("Model output", options=available_modes, index=mode_default)

proba = np.array(probas_dict[mode_choice], dtype=float)
if len(proba) != len(df_index):
    st.error("Cached probabilities do not align with the current test index. Please re-run Train & Compare.")
    st.stop()

# Threshold & metrics
st.subheader("3) Threshold and metrics")
thr = st.slider("Decision threshold", 0.0, 1.0, float(default_thr), 0.01)
preds = (proba >= thr).astype(int)

tp = int(np.sum((preds == 1) & (y_test == 1)))
fp = int(np.sum((preds == 1) & (y_test == 0)))
tn = int(np.sum((preds == 0) & (y_test == 0)))
fn = int(np.sum((preds == 0) & (y_test == 1)))
prec = tp / (tp + fp) if (tp + fp) else 0.0
rec  = tp / (tp + fn) if (tp + fn) else 0.0
f1   = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Precision", f"{prec:.3f}")
c2.metric("Recall", f"{rec:.3f}")
c3.metric("F1", f"{f1:.3f}")
c4.metric("Threshold", f"{thr:.2f}")

st.write("**Confusion Matrix**")
st.write(pd.DataFrame([[tn, fp],[fn, tp]], index=["Actual 0","Actual 1"], columns=["Pred 0","Pred 1"]))

# Flagged rows
st.subheader("4) Review flagged rows")
flag_idx = np.where(preds == 1)[0]
if len(flag_idx) == 0:
    st.info("No rows flagged at this threshold. Lower the threshold to see candidates.")
else:
    flagged_indices = df_index[flag_idx]
    flagged_rows = full_df.loc[flagged_indices].copy()
    flagged_rows["ycift_proba"] = proba[flag_idx]
    flagged_rows = flagged_rows.sort_values("ycift_proba", ascending=False)

    st.dataframe(flagged_rows.head(200), use_container_width=True, height=420)
    st.download_button(
        "Download all flagged rows (CSV)",
        data=flagged_rows.to_csv(index=False).encode("utf-8"),
        file_name=f"flagged_{mode_choice.replace(' ','_')}_thr{thr:.2f}.csv",
        mime="text/csv"
    )

# Optional: explanations (if we have a model)
st.subheader("5) Explanations (optional)")
explainable = None
for k, mdl in models.items():
    if k in mode_choice:
        explainable = mdl
        break

if explainable is None:
    st.caption("No model object cached for this output. Revisit Train & Compare so it saves the best model.")
else:
    try:
        import shap
        feature_names = getattr(explainable, "feature_names_in_", None)
        if feature_names is None:
            st.caption("This model doesn’t expose feature names; SHAP will use all numeric columns.")
            feature_names = full_df.select_dtypes(include=["number"]).columns.tolist()

        X_test_view = full_df.loc[df_index, feature_names].replace([np.inf, -np.inf], np.nan).fillna(0)
        top_k = st.slider("Explain top N flagged by probability", 5, min(100, len(flag_idx) if len(flag_idx) else 5), 10)

        if len(flag_idx) > 0:
            top_rows = X_test_view.iloc[flag_idx].copy()
            top_rows = top_rows.iloc[np.argsort(-proba[flag_idx])[:top_k]]

            with st.spinner("Computing SHAP explanations…"):
                expl = shap.TreeExplainer(explainable)
                shap_vals = expl.shap_values(top_rows)

            mean_abs = np.abs(shap_vals).mean(axis=0)
            imp_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False).head(20)
            st.subheader("Top contributing features (mean |SHAP|)")
            st.bar_chart(imp_df.set_index("feature"))
            st.caption("Higher mean |SHAP| = stronger contribution to raising/lowering fraud risk on these flagged rows.")
        else:
            st.info("No flagged rows to explain at the current threshold.")
    except Exception as e:
        st.caption(f"Explanations unavailable: {e}")
