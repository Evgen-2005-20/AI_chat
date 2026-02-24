import streamlit as st
from PIL import Image
from model.model import predict_color
import numpy as np

st.title("AI Color Detection App")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    img_array = np.array(image)

    predicted_color = predict_color(img_array)

    st.session_state.messages.append({
        "role": "assistant",
        "content": f"Detected color: {predicted_color}"
    })

    with st.chat_message("assistant"):
        st.write(f"Detected color: {predicted_color}")