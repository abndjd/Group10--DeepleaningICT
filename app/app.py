import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.placeholder import PlaceholderModel

st.set_page_config(
    page_title="Vietnamese Spam Review Detection",
    page_icon="🔎",
)

st.title("Vietnamese Spam Review Detection")
st.write(
    "Week 1 integration demo. "
    "The real model will be connected later."
)

model = PlaceholderModel()

review_text = st.text_area(
    "Enter a Vietnamese review",
    placeholder="Nhập nội dung review ở đây...",
    height=150,
)

if st.button("Predict"):
    if not review_text.strip():
        st.warning("Please enter a review before prediction.")
    else:
        result = model.predict(review_text)

        st.subheader("Prediction Result")

        if result["predicted_class"] is None:
            st.info("Model placeholder is currently active.")
        else:
            st.write(f"Predicted class: {result['predicted_class']}")

        st.write("Probabilities:")
        st.write(result["probabilities"])
        st.write(
            f"Inference time: "
            f"{result['inference_time']:.6f} seconds"
        )
