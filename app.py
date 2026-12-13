import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("car_price_model.joblib")

model = load_model()

st.title("🚗 Car Price Prediction App")
st.write(
    "Select the vehicle specifications below to estimate the market price "
    "using our trained Random Forest machine learning pipeline."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox(
        "Car Brand",
        options=[
            "alfa-romeo", "audi", "bmw", "buick", "chevrolet", "dodge",
            "honda", "isuzu", "jaguar", "mazda", "mercury", "mitsubishi",
            "nissan", "peugeot", "plymouth", "porsche", "renault", "saab",
            "subaru", "toyota", "volkswagen", "volvo"
        ],
        index=19  # Default: toyota
    )
    fueltype = st.selectbox("Fuel Type", options=["gas", "diesel"])
    aspiration = st.selectbox("Aspiration", options=["std", "turbo"])
    carbody = st.selectbox(
        "Body Style",
        options=["sedan", "hatchback", "wagon", "hardtop", "convertible"]
    )
    drivewheel = st.selectbox("Drive Wheel", options=["fwd", "rwd", "4wd"])

with col2:
    enginesize = st.slider("Engine Size (cc / cu in)", min_value=60, max_value=330, value=130, step=2)
    horsepower = st.slider("Horsepower (HP)", min_value=48, max_value=290, value=110, step=2)
    curbweight = st.number_input("Curb Weight (lbs)", min_value=1480, max_value=4100, value=2550, step=25)
    carwidth = st.slider("Car Width (inches)", min_value=60.0, max_value=72.5, value=65.9, step=0.1)
    citympg = st.slider("City MPG", min_value=13, max_value=49, value=25, step=1)
    highwaympg = st.slider("Highway MPG", min_value=16, max_value=54, value=30, step=1)

# Assemble DataFrame matching exact feature names expected by the saved Pipeline
input_df = pd.DataFrame([{
    "brand": brand,
    "fueltype": fueltype,
    "aspiration": aspiration,
    "carbody": carbody,
    "drivewheel": drivewheel,
    "enginesize": enginesize,
    "horsepower": horsepower,
    "curbweight": curbweight,
    "carwidth": carwidth,
    "citympg": citympg,
    "highwaympg": highwaympg
}])

st.divider()

if st.button("Predict Car Price", type="primary", use_container_width=True):
    predicted_price = model.predict(input_df)[0]
    st.success(f"### Estimated Car Price: **${predicted_price:,.2f}**")
    st.caption("Model: Random Forest Regressor trained on CarPrice_Assignment dataset (R² = 0.958).")
