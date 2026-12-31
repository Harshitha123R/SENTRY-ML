"""Streamlit front end: streamlit run app.py"""
from html import escape

import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from src import config
from src.decision_engine import ACCEPT, REJECT, UNCERTAIN, Thresholds, decide
from src.ood_detection import energy_score
from src.uncertainty import predictive_entropy, probabilities
from src.utils import load_model, preprocess_image

st.set_page_config(page_title="PROJECT SENTRY", page_icon="🛡️", layout="wide")

STYLE = {ACCEPT: ("#1a7f5a", "Prediction accepted"),
         UNCERTAIN: ("#a86200", "Flagged for human review"),
         REJECT: ("#b3261e", "Prediction rejected")}


@st.cache_resource
def load_artifacts():
    return load_model(device=torch.device("cpu")), Thresholds.load()


st.title("PROJECT SENTRY")
st.subheader("An Intelligent ML System That Knows When Not to Predict.")

try:
    model, saved = load_artifacts()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

with st.sidebar:
    st.header("Image preparation")
    invert = st.radio("Invert colours", ["auto", "yes", "no"], horizontal=True,
                      help="The model expects a light digit on a dark background.")
    center = st.checkbox("Crop and centre like MNIST", value=True)
    st.header("Decision thresholds")
    st.caption("Defaults come from MNIST validation data. Changes apply to this session only.")
    t = Thresholds(
        energy=st.number_input("Reject if energy is above", value=saved.energy, step=0.5),
        confidence=st.number_input("Minimum confidence", 0.0, 1.0, saved.confidence,
                                   step=0.001, format="%.4f"),
        entropy=st.number_input("Maximum entropy", 0.0, 1.0, saved.entropy,
                                step=0.001, format="%.4f"),
        temperature=saved.temperature,
    )

upload = st.file_uploader("Upload an image of a handwritten digit (or anything else)",
                          type=["png", "jpg", "jpeg", "bmp", "webp"])
if upload is None:
    st.info("Upload an image to see the prediction and the checks behind it.")
    st.stop()

try:
    image = Image.open(upload)
    x, seen = preprocess_image(image, invert, center)
except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
    st.error("This file could not be read as an image. Try a PNG or JPEG.")
    st.stop()

with torch.no_grad():
    logits = model(x)
probs = probabilities(logits)[0]
confidence, pred = probs.max(0)
confidence, pred = confidence.item(), pred.item()
entropy = predictive_entropy(logits).item()
energy = energy_score(logits, t.temperature).item()
result = decide(confidence, entropy, energy, t)
colour, headline = STYLE[result.outcome]

left, right = st.columns([1, 2], gap="large")
with left:
    st.image(image, caption="Your upload", width=220)
    st.image(seen.resize((220, 220), Image.NEAREST), caption="What the model sees (28×28)")

with right:
    answer = {ACCEPT: f"Digit {pred}", UNCERTAIN: f"Possibly {pred}",
              REJECT: "No digit reported"}[result.outcome]
    reasons = "".join(f"<li>{escape(r)}</li>" for r in result.reasons)
    st.markdown(
        f'<div style="border-left:10px solid {colour};padding:.4rem 1.2rem;margin-bottom:1rem">'
        f'<div style="color:{colour};font-weight:700">{result.outcome}: {headline}</div>'
        f'<div style="font-size:2.6rem;font-weight:700">{answer}</div>'
        f"<ul>{reasons}</ul></div>", unsafe_allow_html=True)

    st.dataframe(pd.DataFrame([
        ["Energy (familiarity)", f"{energy:.2f}", f"≤ {t.energy:.2f}", energy <= t.energy],
        ["Confidence (MSP)", f"{confidence:.4f}", f"≥ {t.confidence:.4f}", confidence >= t.confidence],
        ["Entropy (uncertainty)", f"{entropy:.4f}", f"≤ {t.entropy:.4f}", entropy <= t.entropy],
    ], columns=["Check", "Value", "Required", "Passed"]), hide_index=True)

    if result.outcome != REJECT:
        st.caption("Softmax probability per class (not a calibrated chance of being right)")
        st.bar_chart(pd.DataFrame({"probability": probs.numpy()}, index=[str(i) for i in range(10)]))
    st.caption("An ACCEPT is not a guarantee: some unfamiliar images can pass every check.")
