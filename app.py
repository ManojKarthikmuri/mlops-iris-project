import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("model.pkl")

st.title("Iris Flower Classification")

sl = st.number_input("Sepal Length")
sw = st.number_input("Sepal Width")
pl = st.number_input("Petal Length")
pw = st.number_input("Petal Width")

if st.button("Predict"):

    data = np.array([[sl, sw, pl, pw]])

    prediction = model.predict(data)[0]

    st.success(f"Predicted Species: {prediction}")