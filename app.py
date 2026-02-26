import streamlit as st
import numpy as np
import joblib
import cv2

from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="MNIST Canvas", page_icon="✏️")

st.title("Rita en siffra (0–9)")
st.write("Rita med musen och klicka på Predict")


model = joblib.load("mnist_model.pkl")


canvas_result = st_canvas(
    fill_color="black",
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if st.button("Predict"):
    if canvas_result.image_data is not None:

        img = canvas_result.image_data

        
        img_gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY)

        
        img_resized = cv2.resize(img_gray, (28, 28))

        
        img_flat = img_resized.reshape(1, -1)

        prediction = model.predict(img_flat)
        probabilities = model.predict_proba(img_flat)

        st.success(f"Prediktion: {prediction[0]}")

        st.subheader("Sannolikheter:")
        for i, prob in enumerate(probabilities[0]):
            st.write(f"{i}: {prob:.4f}")