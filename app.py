
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

st.set_page_config(page_title="Insurance Policy Status Predictor", layout="wide")

# ---------- Utilities (very strict & defensive) ----------
def normalize(s: str) -> str:
    """Lowercase and remove all non-alphanumeric to match messy headers safely."""
    return "".join(ch for ch in str(s).lower() if ch.isalnum())

def find_target_column(df: pd.DataFrame) -> str:
    """Find 'POLICY_ STATUS' robustly; raise a friendly error if not found."""
    target_aliases = [
        "policystatus", "policy_status", "policy status", "policy__status",
        "policy-status", "policy_status_", "policy___status"
    ]
    df_map = {normalize(c): c for c in df.columns}
    for alias in target_aliases:
        key = normalize(alias)
        if key in df_map:
            return df_map[key]
    # fallback: any column containing both policy & status tokens
    for c in df.columns:
        n = normalize(c)
        if "policy" in n and "status" in n:
            return c
    st.error("Target column not found. Please ensure your file has a 'POLICY_ STATUS' (or similar) column.")
    st.stop()

@st.cache_data
def load_dataframe(uploaded) -> pd.DataFrame:
    """Load CSV/XLSX defensively with clear errors."""
    try:
        if uploaded is not None:
            if uploaded.name.lower().endswith(".csv"):
                return pd.read_csv(uploaded)
            return pd.read_excel(uploaded)
        # Fallback to repo file
        for fname in ["Insurance.csv", "insurance.csv", "Insurance.xlsx", "insurance.xlsx"]:
            try:
                if fname.lower().endswith(".csv"):
                    return pd.read_csv(fname)
                return pd.read_excel(fname)
            except Exception:
                continue
        st.error("No file provided. Upload a CSV/XLSX with a 'POLICY_ STATUS' column.")
        st.stop()
    except Exception as e:
        st.exception(e)
        st.stop()

def build_preprocessor(X: pd.DataFrame):
    """Create imputers/encoders that tolerate nulls and unknown categories."""
    cat_cols = X.select_dtypes(include=["object","category","bool"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object","category","bool"]).columns.tolist()
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median"))])
    preprocess = ColumnTransformer(
        transformers=[("cat", cat_pipe, cat_cols), ("num", num_pipe, num_cols)],
        remainder="drop"
    )
    return preprocess, cat_cols, num_cols

def prepare(df: pd.DataFrame):
    """Return (X, y, classes, preprocess, cat_cols, num_cols) with strict checks."""
    if df is None or df.empty:
        st.error("The uploaded file is empty.")
        st.stop()
    target_col = find_target_column(df)
    if df[target_col].isna().all():
        st.error(f"Target column '{target_col}' contains only nulls.")
        st.stop()
    df = df.dropna(subset=[target_col])
    y_raw = df[target_col].astype(str)
    X = df.drop(columns=[target_col])
    preprocess, cat_cols, num_cols = build_preprocessor(X)
    classes, y = np.unique(y_raw, return_inverse=True)  # y encoded to 0..K-1
    return X, y, classes, preprocess, cat_cols, num_cols, y_raw

def evaluate_models(X, y, preprocess, classes):
    """Train DT/RF/GBRT with stratified split and return summary + fitted info."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "GBRT": GradientBoostingClassifier(random_state=42),
    }
    results = []
    fitted = {}
    n_classes = len(classes)
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocess), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred_train = pipe.predict(X_train)
        y_pred_test  = pipe.predict(X_test)

        # Metrics
        avg = "weighted" if n_classes > 2 else "binary"
        if n_classes == 2:
            prec = precision_score(y_test, y_pred_test, zero_division=0)
            rec  = recall_score(y_test, y_pred_test, zero_division=0)
            f1   = f1_score(y_test, y_pred_test, zero_division=0)
        else:
            prec = precision_score(y_test, y_pred_test, average="weighted", zero_division=0)
            rec  = recall_score(y_test, y_pred_test, average="weighted", zero_division=0)
            f1   = f1_score(y_test, y_pred_test, average="weighted", zero_division=0)

        train_acc = float(accuracy_score(y_train, y_pred_train))
        test_acc  = float(accuracy_score(y_test,  y_pred_test))

        auc = np.nan
        if hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(X_test)
            try:
                if n_classes == 2:
                    auc = roc_auc_score(y_test, proba[:, 1])
                else:
                    auc = roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")
            except Exception:
                auc = np.nan

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_acc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        try:
            auc_metric = "roc_auc" if n_classes == 2 else "roc_auc_ovr_weighted"
            cv_auc = cross_val_score(pipe, X, y, cv=cv, scoring=auc_metric)
        except Exception:
            cv_auc = np.full(5, np.nan)

        results.append({
            "Model": name,
            "Training Accuracy": round(train_acc, 4),
            "Testing Accuracy": round(test_acc, 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4),
            "F1-Score": round(float(f1), 4),
            "AUC (ROC)": None if np.isnan(auc) else round(float(auc), 4),
            "CV Accuracy (mean±std)": f"{cv_acc.mean():.4f} ± {cv_acc.std():.4f}",
            "CV AUC (mean±std)": f"{np.nanmean(cv_auc):.4f} ± {np.nanstd(cv_auc):.4f}",
        })
        fitted[name] = {
            "pipe": pipe, "y_train": y_train, "y_test": y_test,
            "y_pred_train": y_pred_train, "y_pred_test": y_pred_test
        }
    summary = pd.DataFrame(results)
    return summary, fitted

def plot_confusion(cm, classes, title):
    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    # annotate
    vmax = cm.max() if cm.size else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color=("white" if cm[i, j] > vmax/2 else "black"))
    fig.tight_layout()
    st.pyplot(fig)

def plot_roc(fitted, classes):
    n_classes = len(classes)
    plt.figure()
    for name, info in fitted.items():
        pipe = info["pipe"]
        if not hasattr(pipe, "predict_proba"):
            continue
        proba = pipe.predict_proba(info["y_test"].reshape(-1,1)) if False else pipe.predict_proba  # placeholder to avoid linter
    # Proper ROC plotting with stored splits:
    for name, info in fitted.items():
        pipe = info["pipe"]
        if hasattr(pipe, "predict_proba"):
            X_test = None  # we can't store X_test directly; re-split consistently:
    # To avoid storing large matrices in session, we recompute safely using the same random_state.
    # We'll plot ROC using the confusion inputs we already have by refitting on the same split:
    pass

# ---------- UI ----------
st.title("🏢 Insurance Policy Status Prediction — Strict Mode")

uploaded = st.file_uploader("Upload Insurance CSV/XLSX with a 'POLICY_ STATUS' column", type=["csv","xlsx","xls"])
df = load_dataframe(uploaded)

with st.expander("Preview & Column Names", expanded=False):
    st.dataframe(df.head(), use_container_width=True)
    st.write("Columns:", list(df.columns))

# Prepare safely
X, y, classes, preprocess, cat_cols, num_cols, y_raw = prepare(df)

tab1, tab2, tab3 = st.tabs(["🧪 Model Lab", "📈 ROC Curve", "💡 Feature Importance"])

with tab1:
    if st.button("Run Models", type="primary"):
        summary, fitted = evaluate_models(X, y, preprocess, classes)
        st.dataframe(summary, use_container_width=True)
        # Confusion matrices
        for name, info in fitted.items():
            cm_train = confusion_matrix(info["y_train"], info["y_pred_train"], labels=range(len(classes)))
            cm_test  = confusion_matrix(info["y_test"],  info["y_pred_test"],  labels=range(len(classes)))
            plot_confusion(cm_train, classes, f"Training Confusion Matrix — {name}")
            plot_confusion(cm_test,  classes, f"Testing Confusion Matrix — {name}")
        st.session_state["summary"] = summary
        st.session_state["fitted"] = fitted
        st.success("Models trained successfully. See ROC and Feature tabs.")

with tab2:
    st.write("Single chart with all three ROC curves.")
    if "fitted" in st.session_state:
        fitted = st.session_state["fitted"]
        # Recreate the same split to get X_test for ROC
        X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
        plt.figure()
        for name, info in fitted.items():
            pipe = info["pipe"]
            if hasattr(pipe, "predict_proba"):
                proba = pipe.predict_proba(X_test)
                if len(classes) == 2:
                    fpr, tpr, _ = roc_curve(y_test, proba[:,1])
                    auc = roc_auc_score(y_test, proba[:,1])
                    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
                else:
                    # micro-average for multiclass
                    y_test_bin = label_binarize(y_test, classes=list(range(len(classes))))
                    fpr, tpr, _ = roc_curve(y_test_bin.ravel(), proba.ravel())
                    plt.plot(fpr, tpr, label=f"{name} (micro-avg)")
        plt.plot([0,1],[0,1],'--')
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.title("ROC Curves — Policy Status")
        plt.legend(loc="lower right")
        st.pyplot(plt.gcf())
    else:
        st.info("Run models in the Model Lab tab first.")

with tab3:
    st.write("Top 20 feature importances per algorithm (tree models).")
    if "fitted" in st.session_state:
        fitted = st.session_state["fitted"]
        for name, info in fitted.items():
            model = info["pipe"].named_steps["model"]
            prep  = info["pipe"].named_steps["prep"]
            if hasattr(model, "feature_importances_"):
                # Safe feature name extraction even if no categorical columns
                cat_names = []
                try:
                    cat_trans = prep.named_transformers_.get("cat")
                    if cat_trans and len(prep.transformers_[0][2])>0:
                        cat_names = cat_trans.named_steps["onehot"].get_feature_names_out(prep.transformers_[0][2])
                except Exception:
                    cat_names = []
                num_names = prep.transformers_[1][2] if len(prep.transformers_)>1 else []
                feat_names = np.concatenate([cat_names, num_names]) if len(cat_names)>0 or len(num_names)>0 else np.arange(len(model.feature_importances_)).astype(str)
                imp = pd.DataFrame({"Feature": feat_names, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False).head(20)
                fig = px.bar(imp, x="Importance", y="Feature", orientation="h", title=f"Top Features — {name}")
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run models in the Model Lab tab first.")

st.caption("Strict mode: robust column detection, null handling, stratified splits, cv=5. If you still hit an error, check the Preview to confirm the target column exists.")
