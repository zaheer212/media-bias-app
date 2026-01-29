import streamlit as st
from transformers import pipeline
import os

@st.cache_resource
def load_model():
    model_path = "bias_model_finetuned"

    return pipeline(
        "text-classification",
        model=model_path,
        tokenizer=model_path
    )

classifier = load_model()

label_map = {
    "LABEL_0": "Left",
    "LABEL_1": "Neutral",
    "LABEL_2": "Right"
}

st.title("📰 Media Bias Detection")

headline = st.text_input("Enter headline:")

if st.button("Analyze"):
    if headline.strip():
        result = classifier(headline)[0]
        label = label_map[result["label"]]
        confidence = result["score"]

        st.success(f"Prediction: {label}")
        st.write(f"Confidence: {confidence:.2f}")
    else:
        st.warning("Please enter text.")

