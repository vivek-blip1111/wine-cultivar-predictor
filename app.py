import joblib
import pandas as pd
import streamlit as st

@st.cache_resource
def load_bundle():
    return joblib.load("model.joblib")

st.title("Wine Cultivar Predictor")
st.write("Move the sliders to describe a wine, then press Predict.")

try:
    bundle = load_bundle()
except Exception:
    st.error("Model file not found. Please keep model.joblib in the same folder.")
    st.stop()

model = bundle["model"]
features = bundle["features"]
ranges = bundle["ranges"]

values = {}
for f in features:
    lo, hi, med = ranges[f]
    values[f] = st.slider(f.replace("_", " ").title(), lo, hi, med)

if st.button("Predict"):
    try:
        X = pd.DataFrame([values], columns=features)
        pred = model.predict(X)[0]
        conf = model.predict_proba(X)[0].max()
        st.success(f"Predicted: Cultivar {pred + 1}")
        st.caption(f"Confidence: {conf:.0%}. Trained on the scikit-learn Wine dataset.")
    except Exception:
        st.error("Something went wrong. Please try again.")
