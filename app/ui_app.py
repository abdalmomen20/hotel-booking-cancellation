import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

st.set_page_config(
    page_title="Hotel Booking Cancellation Predictor",
    page_icon="🏨",
    layout="wide"
)

def _patch_sklearn_compatibility(est):
    """Ensure SimpleImputer artifacts pickled on older scikit-learn versions have _fill_dtype."""
    if isinstance(est, SimpleImputer) and hasattr(est, "_fit_dtype") and not hasattr(est, "_fill_dtype"):
        est._fill_dtype = est._fit_dtype
    if hasattr(est, "steps"):
        for _, step in est.steps:
            _patch_sklearn_compatibility(step)
    if hasattr(est, "transformers_"):
        for _, trans, _ in est.transformers_:
            _patch_sklearn_compatibility(trans)

@st.cache_resource
def load_assets():
    model_path = Path(os.getenv("MODEL_PATH", ROOT_DIR / "models" / "hotel_cancellation_pipeline.joblib"))
    data_path = ROOT_DIR / "data" / "hotel_bookings_sample_20000.csv"
    
    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    _patch_sklearn_compatibility(pipeline)
    
    feature_names = artifact["feature_names"]
    categorical_features = artifact["categorical_features"]
    target_names = {int(k): v for k, v in artifact["target_names"].items()}
    
    df = pd.read_csv(data_path)
    return pipeline, feature_names, categorical_features, target_names, df

def to_model_value(name, value, categorical_features):
    if value is None or value == "":
        return np.nan
    if name in categorical_features and isinstance(value, float) and value.is_integer():
        return str(int(value))
    return value

st.title("🏨 Hotel Booking Cancellation Prediction")
st.caption(
    "Educational demonstration: The model was trained on a balanced (oversampled) dataset, "
    "so predicted probabilities are higher than the real cancellation rate—use the class prediction "
    "or compare probabilities across bookings."
)

try:
    pipeline, FEATURE_NAMES, CATEGORICAL_FEATURES, TARGET_NAMES, df = load_assets()
except Exception as e:
    st.error(f"Error loading model or dataset: {e}")
    st.stop()

st.subheader("📋 Booking Features")

cols = st.columns(3)
input_data = {}

for idx, name in enumerate(FEATURE_NAMES):
    col_box = cols[idx % 3]
    label = name.replace("_", " ").title()
    
    if name in CATEGORICAL_FEATURES:
        if name in df.columns:
            raw_opts = df[name].dropna().unique().tolist()
            options = [str(int(x)) if isinstance(x, float) and x.is_integer() else str(x) for x in raw_opts]
            options = sorted(list(set(options)))
        else:
            options = ["0", "1"]
        input_data[name] = col_box.selectbox(label, options=options)
    else:
        if name in df.columns and pd.api.types.is_numeric_dtype(df[name]):
            med = df[name].median()
            default_val = float(med) if pd.notnull(med) else 0.0
        else:
            default_val = 0.0
        input_data[name] = col_box.number_input(label, value=default_val)

st.markdown("---")

if st.button("🔮 Predict Cancellation", type="primary", use_container_width=True):
    try:
        input_df = pd.DataFrame(
            [[to_model_value(name, input_data[name], CATEGORICAL_FEATURES) for name in FEATURE_NAMES]],
            columns=FEATURE_NAMES
        )
        input_df[CATEGORICAL_FEATURES] = input_df[CATEGORICAL_FEATURES].astype(object)

        prediction = int(pipeline.predict(input_df)[0])
        probabilities = pipeline.predict_proba(input_df)[0]
        pred_label = TARGET_NAMES[prediction]
        probs_dict = {
            TARGET_NAMES[int(class_id)]: round(float(prob), 4)
            for class_id, prob in zip(pipeline.classes_, probabilities)
        }

        if prediction == 1:
            st.error(f"⚠️ **Prediction: {pred_label}**")
        else:
            st.success(f"✅ **Prediction: {pred_label}**")

        st.write("**Class Probabilities:**")
        st.json(probs_dict)

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")