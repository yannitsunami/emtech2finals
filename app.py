import streamlit as st
import tensorflow as tf
import requests
import os
from PIL import Image
import numpy as np

MODEL_URL = "https://drive.google.com/uc?export=download&id=1T-uWGdswkw6rg0DlTJYgXCWTUdUwy4lh"
MODEL_PATH = "gold_silver_model.h5"

def download_model():
    response = requests.get(MODEL_URL, stream=True)
    if response.status_code == 200:
        with open(MODEL_PATH, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
    else:
        st.error("Failed to download model.")

if not os.path.exists(MODEL_PATH):
    download_model()

if os.path.getsize(MODEL_PATH) < 1000:
    st.error("Model file is incomplete.")
    st.stop()

model = tf.keras.models.load_model(MODEL_PATH)

st.title("🪙 Gold vs Silver Classifier")

uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "png", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file).resize((128,128))
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_array = np.array(image)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
    label = "Gold" if prediction > 0.5 else "Silver"
    st.write(f"Prediction: **{label}**")
