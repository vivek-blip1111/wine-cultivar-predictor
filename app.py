from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.joblib"


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


st.title("Wine Cultivar Predictor")
st.write("Move the sliders to describe a wine, then press Predict.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Please keep model.joblib in the same folder as app.py.")
    st.stop()

try:
    bundle = load_bundle()
except Exception as e:
    st.error("model.joblib was found but could not be loaded.")
    st.exception(e)
    st.stop()

model = bundle["model"]
features = bundle["features"]
ranges = bundle["ranges"]

values = {}
for f in features:
    lo, hi, med = (float(x) for x in ranges[f])
    values[f] = st.slider(f.replace("_", " ").title(), lo, hi, med)

if st.button("Predict"):
    try:
        X = pd.DataFrame([values], columns=features)
        pred = int(model.predict(X)[0])
        conf = float(model.predict_proba(X)[0].max())
        st.success(f"Predicted: Cultivar {pred + 1}")
        st.caption(f"Confidence: {conf:.0%}. Trained on the scikit-learn Wine dataset.")
    except Exception as e:
        st.error("Prediction failed.")
        st.exception(e)
