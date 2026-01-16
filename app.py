import streamlit as st
import numpy as np
import joblib
import os

# Load trained model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "car_price_model.pkl"))

st.set_page_config(page_title="Car Price Predictor", layout="centered")
st.title("🚗 Car Price Prediction App")
st.write("Predict car price using selected features")

# ---------------- USER INPUTS ----------------
CarName = st.text_input("Car Brand Name (example: toyota, honda)")

enginesize = st.number_input("Engine Size", min_value=50, max_value=400)
curbweight = st.number_input("Curb Weight", min_value=1000, max_value=5000)
horsepower = st.number_input("Horsepower", min_value=40, max_value=400)

carwidth = st.number_input("Car Width", min_value=60.0, max_value=80.0)
carlength = st.number_input("Car Length", min_value=130.0, max_value=220.0)
wheelbase = st.number_input("Wheelbase", min_value=80.0, max_value=120.0)

citympg = st.number_input("City MPG", min_value=5, max_value=60)
highwaympg = st.number_input("Highway MPG", min_value=5, max_value=70)

boreratio = st.number_input("Bore Ratio", min_value=2.0, max_value=4.5)

# ---------------- ENCODING ----------------
# ⚠️ Must match training encoding
carname_encoded = hash(CarName.lower()) % 1000  

# ---------------- FEATURE ARRAY ----------------
features = np.array([[enginesize, curbweight, highwaympg, horsepower,
                      carname_encoded, carwidth, carlength,
                      citympg, wheelbase, boreratio]])

# ---------------- PREDICTION ----------------
if st.button("Predict Price 💰"):
    prediction = model.predict(features)[0]
    usd_to_inr = 83  # approx
    price_in_inr = prediction * usd_to_inr

    st.success(f"Estimated Car Price: ₹ {price_in_inr:,.2f}")

