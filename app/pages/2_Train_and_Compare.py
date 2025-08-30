import io
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler

st.set_page_config(page_title="YCIFT • Train & Compare", page_icon="🏋️", layout="wide")
st.title("🏋️ Train & Compare — Baseline vs Rebalancing vs Synthetic")

# -------------------------------------------------------
# 1) Get data (reuse from Upload page; fallback to uploader)
# -------------------------------------------------------
st.subheader("1) Data source")
df = None
if "YCIFT_DF" in st.session_state:
    df = st.session_state["YCIFT_DF"]
    st.success(f"Using dataset from Upload page: {st.session_state.get('YCIFT_FILENAME','(unknown)')}")
else:
    uploaded = st.file_uploader("Upload a CSV (e.g., creditcard.csv)", type=["csv"])
    if not uploaded:
        st.info("Upload a CSV to continue.")
        st.stop()
    df = pd.read_csv(io.BytesIO(uploaded.getvalue()))

st.write(f"Loaded **{len(df):,}** rows • **{len(df.columns)}** columns")
st.dataframe(df.head(10), use_container_width=True)

# -------------------------------------------------------
# 2) Configure target
# -------------------------------------------------------
st.subheader("2) Configure target")
cols = df.columns.tolist()
label_default = st.session_state.get("label_column",
    "Class" if "Class" in cols else ("TARGET" if "TARGET" in cols else cols[0])
)
pos_default = st.session_state.get("positive_class", 1)

if label_default not in cols:
    label_default = cols[0]

label_col = st.selectbox("Label (target) column", options=cols, index=cols.index(label_default))
pos_value = st.text_input("Positive class value (e.g., 1 or 'Yes')", value=str(pos_default))

y_raw = df[label_col]
if y_raw.dtype.kind in "iuf":
    try:
        pos_val_cast = float(pos_value)
    except Exception:
        pos_val_cast = 1.0
    y = (y_raw.astype(float) == pos_val_cast).astype(int)
else:
    y = (y_raw.astype(str) == str(pos_value)).astype(int)

# -------------------------------------------------------
# 3) Train/Test split
# -------------------------------------------------------
st.subheader("3) Train/Test split")
test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
random_state = st.number_input("Random state", value=42, step=1)

X = df.drop(columns=[label_col]).select_dtypes(include=["number"]).copy()
if X.shape[1] == 0:
    st.error("No numeric features found after dropping the label column.")
    st.stop()

st.caption("Class balance in full dataset (after target mapping)")
vc = y.value_counts().to_dict()
st.json({int(k): int(v) for k, v in vc.items()})

can_stratify = (0 in vc and 1 in vc and vc[0] >= 2 and vc[1] >= 2)
if not can_stratify:
    st.warning("Not enough samples to stratify. Splitting **without** stratify.")

X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=(y if can_stratify else None),
        random_state=random_state
    )
except ValueError as e:
    st.error(f"Train/test split failed. Details: {e}")
    st.stop()

# -------------------------------------------------------
# 3a) Synthetic generation settings (used by ADASYN/CTGAN)
# -------------------------------------------------------
with st.expander("Synthetic generation settings (for ADASYN / CTGAN)", expanded=False):
    target_minority_ratio = st.slider(
        "Target minority ratio in the **training set** (after synthesis)",
        min_value=0.01, max_value=0.50, value=0.20, step=0.01,
        help="Example: 0.20 means positives ~20% of training samples after synthesis."
    )
    ctgan_epochs = st.slider("CTGAN epochs (only for CTGAN)", 50, 400, 100, 50)
    st.caption("Synthesis applies to the training set only. Test set remains untouched.")

# -------------------------------------------------------
# Helpers
# -------------------------------------------------------
def _best_f1_threshold(y_true, proba):
    p, r, thr = precision_recall_curve(y_true, proba)
    if len(thr) == 0:
        return 0.5, 0.0
    f1 = (2 * p[:-1] * r[:-1]) / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.nanargmax(f1)) if len(f1) else 0
    return float(thr[i]), float(f1[i] if len(f1) else 0.0)

def _recall_at_precision(y_true, proba, min_precision=0.90):
    p, r, _ = precision_recall_curve(y_true, proba)
    out = 0.0
    for pi, ri in zip(p, r):
        if pi >= min_precision:
            out = max(out, float(ri))
    return out

def _ctgan_generate_minority(Xtr: pd.DataFrame, ytr: pd.Series, desired_pos: int, seed: int, epochs: int):
    """Fit CTGAN on positive rows, generate desired_pos synthetic positives with same schema as Xtr."""
    try:
        from sdv.tabular import CTGAN  # pip install sdv
    except Exception as e:
        st.warning(f"CTGAN not available (install with `pip install sdv`). Skipping CTGAN. Details: {e}")
        return None

    pos_rows = Xtr[ytr == 1]
    if len(pos_rows) < 10:
        st.warning("CTGAN skipped: need at least ~10 positive samples in training to fit CTGAN.")
        return None

    # CTGAN expects a full table; we're modeling features only (numeric).
    model = CTGAN(epochs=epochs, cuda=False, verbose=False, random_state=seed)
    try:
        model.fit(pos_rows.reset_index(drop=True))
        synth = model.sample(desired_pos)
        # keep only the original feature columns; fill any NaNs
        synth = synth[Xtr.columns].replace([np.inf, -np.inf], np.nan).fillna(0)
        return synth
    except Exception as e:
        st.warning(f"CTGAN training failed; skipping CTGAN. Details: {e}")
        return None

def train_and_eval(Xtr, ytr, Xte, yte, mode: str, seed: int):
    """
    Return: (result_dict, (prec, rec), model, proba)
    Modes:
      - Baseline (no rebalance)
      - RandomUnderSample (majority ↓)
      - SMOTE (minority ↑)
      - ADASYN (minority ↑, adaptive)
      - CTGAN (minority ↑, generative)
    """
    Xb, yb = Xtr.copy(), ytr.copy()
    spw, note = 1.0, ""

    if mode == "Baseline (no rebalance)":
        binc = np.bincount(yb)
        neg = int(binc[0]) if len(binc) > 0 else 0
        pos = int(binc[1]) if len(binc) > 1 else 0
        spw = float(neg / max(pos, 1)) if pos > 0 else 1.0
        note = f"No rebalance; scale_pos_weight={spw:.2f}"

    elif mode == "RandomUnderSample (majority ↓)":
        rus = RandomUnderSampler(random_state=seed)
        Xb, yb = rus.fit_resample(Xtr, ytr)
        spw = 1.0
        note = f"Under-sampled majority → train size {len(yb):,}"

    elif mode == "SMOTE (minority ↑)":
        if len(np.unique(ytr)) < 2:
            return ({
                "mode": mode, "pr_auc": np.nan, "roc_auc": np.nan, "f1_best": np.nan,
                "best_thr": np.nan, "recall_at_p90": np.nan, "tp": 0, "fn": 0, "tn": 0, "fp": 0,
                "note": "SMOTE skipped: one class in train."
            }, None, None, None)
        k = min(5, max(1, ytr.value_counts().min() - 1))
        sm = SMOTE(random_state=seed, k_neighbors=k)
        Xb, yb = sm.fit_resample(Xtr, ytr)
        spw = 1.0
        note = f"SMOTE over-sampled minority → train size {len(yb):,}"

    elif mode == "ADASYN (minority ↑, adaptive)":
        if len(np.unique(ytr)) < 2:
            return ({
                "mode": mode, "pr_auc": np.nan, "roc_auc": np.nan, "f1_best": np.nan,
                "best_thr": np.nan, "recall_at_p90": np.nan, "tp": 0, "fn": 0, "tn": 0, "fp": 0,
                "note": "ADASYN skipped: one class in train."
            }, None, None, None)
        # ADASYN adapts to harder-to-learn samples
        ada = ADASYN(random_state=seed, n_neighbors=5)
        Xb, yb = ada.fit_resample(Xtr, ytr)
        spw = 1.0
        note = f"ADASYN over-sampled minority → train size {len(yb):,}"

    elif mode == "CTGAN (minority ↑, generative)":
        # compute how many positives we want to reach target_minority_ratio
        binc = np.bincount(yb)
        neg = int(binc[0]) if len(binc) > 0 else 0
        pos = int(binc[1]) if len(binc) > 1 else 0
        desired_pos = int(np.ceil((target_minority_ratio * (neg + pos)) / (1 - target_minority_ratio)))
        add_pos = max(0, desired_pos - pos)

        if add_pos == 0:
            note = "CTGAN skipped: training already meets/exceeds target minority ratio."
        else:
            synth = _ctgan_generate_minority(Xb, yb, add_pos, seed=seed, epochs=ctgan_epochs)
            if synth is not None and len(synth) > 0:
                Xb = pd.concat([Xb, synth], axis=0, ignore_index=True)
                yb = pd.concat([yb, pd.Series(np.ones(len(synth), dtype=int))], axis=0, ignore_index=True)
                note = f"CTGAN generated +{len(synth):,} synthetic positives → train size {len(yb):,}"
            else:
                note = "CTGAN unavailable or failed; falling back to baseline."
        spw = 1.0

    else:
        raise ValueError(f"Unknown mode: {mode}")

    model = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        random_state=seed, n_jobs=-1, eval_metric="logloss",
        scale_pos_weight=spw, verbosity=0
    )
    model.fit(Xb, yb)

    proba = model.predict_proba(Xte)[:, 1]
    preds = (proba >= 0.5).astype(int)

    pr_auc = float(average_precision_score(yte, proba))
    roc = float(roc_auc_score(yte, proba)) if len(np.unique(yte)) > 1 else np.nan
    best_thr, f1_best = _best_f1_threshold(yte, proba)
    rec_at_p90 = _recall_at_precision(yte, proba, 0.90)
    tn, fp, fn, tp = confusion_matrix(yte, preds).ravel()

    res = {
        "mode": mode, "pr_auc": pr_auc, "roc_auc": roc,
        "f1_best": f1_best, "best_thr": best_thr,
        "recall_at_p90": rec_at_p90,
        "tp": int(tp), "fn": int(fn), "tn": int(tn), "fp": int(fp),
        "note": note
    }
    p, r, _ = precision_recall_curve(yte, proba)
    return res, (p, r), model, proba

# -------------------------------------------------------
# 4) Train & Compare
# -------------------------------------------------------
st.subheader("4) Train & Compare")

compare_modes = st.multiselect(
    "Select training approaches to compare",
    [
        "Baseline (no rebalance)",
        "RandomUnderSample (majority ↓)",
        "SMOTE (minority ↑)",
        "ADASYN (minority ↑, adaptive)",
        "CTGAN (minority ↑, generative)",
    ],
    default=[
        "Baseline (no rebalance)",
        "SMOTE (minority ↑)",
        "CTGAN (minority ↑, generative)",
    ]
)

run_compare = st.button("Run comparison", type="primary")

if run_compare:
    with st.spinner("Training and evaluating selected approaches…"):
        results, curves, models, probas = [], {}, {}, {}
        for m in compare_modes:
            res, pr_curve, mdl, proba = train_and_eval(X_train, y_train, X_test, y_test, m, random_state)
            results.append(res)
            if pr_curve is not None: curves[m] = pr_curve
            if mdl is not None: models[m] = mdl
            if proba is not None: probas[m] = proba

    df_res = pd.DataFrame(results).sort_values(by="pr_auc", ascending=False)
    st.subheader("Results")
    st.dataframe(
        df_res[["mode","pr_auc","roc_auc","f1_best","best_thr","recall_at_p90","tp","fn","tn","fp","note"]],
        use_container_width=True
    )

    if curves:
        st.subheader("Precision–Recall Curves")
        fig = plt.figure(figsize=(7, 5))
        for mode, (prec, rec) in curves.items():
            plt.plot(rec, prec, linewidth=2, label=mode)
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR Curves")
        plt.grid(alpha=0.3); plt.legend()
        st.pyplot(fig)

    st.caption("Evaluation is always on the untouched test set. Rebalancing/synthesis is applied to the training set only.")

    # Save for Flagged Transactions page
    try:
        best_mode = df_res.iloc[0]["mode"]
        default_thr = float(df_res.iloc[0]["best_thr"]) if "best_thr" in df_res.columns else 0.5
        if best_mode not in models or best_mode not in probas:
            _, _, best_model, best_proba = train_and_eval(X_train, y_train, X_test, y_test, best_mode, random_state)
            models[best_mode] = best_model
            probas[f"{best_mode}_retrained"] = best_proba

        st.session_state["YCIFT_STATE"] = {
            "df_index": X_test.index,
            "X_test_cols": X_test.columns.tolist(),
            "y_test": y_test.values,
            "probas": probas,
            "best_mode": best_mode,
            "default_thr": default_thr,
            "models": {best_mode: models[best_mode]},
        }
        st.success("Saved results for the Flagged Transactions page ✅")
    except Exception as e:
        st.warning(f"Could not cache results for Flagged page: {e}")
else:
    st.info("Pick one or more approaches and click **Run comparison**.")
