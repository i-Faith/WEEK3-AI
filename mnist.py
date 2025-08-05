# app.py
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

st.title("MNIST Digit Classifier")

uploaded_file = st.file_uploader("Upload a handwritten digit image (28x28, grayscale)", type=["png", "jpg", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("L")
    image = ImageOps.invert(image)
    image = image.resize((28, 28))
    img_array = np.array(image).reshape(1, 28, 28)
    img_array = img_array / 255.0  # Normalize the image

    model = tf.keras.models.load_model("mnist_model.h5")  # Replace with your trained model path
    prediction = np.argmax(model.predict(img_array), axis=1)

    st.image(image, caption="Input Image", width=150)
    st.write(f"### Predicted Digit: {prediction[0]}")
    



