from pathlib import Path
import pickle

import numpy as np
import streamlit as st

MODEL_PATH = Path(__file__).with_name("heartdisease_model.sav")

st.set_page_config(
    page_title="Heart Disease Classification Demo",
    page_icon="🫀",
    layout="centered",
)

@st.cache_resource
def load_model():
    """Load the model artifact committed with this application."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "heartdisease_model.sav is missing. Keep the model file beside this app."
        )
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)

def predict(model, values):
    """Pass features to the model in the exact order used during training."""
    features = np.asarray(values, dtype=float).reshape(1, -1)
    return int(model.predict(features)[0])

def main():
    st.title("Heart Disease Classification")
    st.caption("Interactive machine-learning project · Educational demonstration")
    st.warning(
        "This model is not a medical device and cannot diagnose, rule out, or predict "
        "an individual's actual health status. Do not use this result for healthcare "
        "decisions. Consult a qualified healthcare professional for medical concerns."
    )

    try:
        model = load_model()
    except Exception as exc:
        st.error(f"The model could not be loaded: {exc}")
        st.stop()

    st.write(
        "Enter the 13 input values below and select **Run prediction**. "
        "The interface sends the values to the saved classification model."
    )

    with st.form("prediction_form"):
        st.subheader("Patient feature inputs")
        left, right = st.columns(2)

        with left:
            age = st.number_input("Age (years)", min_value=15, max_value=80, value=45, step=1)
            sex = st.selectbox("Sex (dataset encoding)", [0, 1], format_func=lambda x: "Female (0)" if x == 0 else "Male (1)")
            chest_pain = st.selectbox("Chest pain category (0–3)", [0, 1, 2, 3])
            blood_pressure = st.number_input("Resting blood pressure", min_value=94, max_value=200, value=120, step=1)
            cholesterol = st.number_input("Serum cholesterol", min_value=131, max_value=290, value=200, step=1)
            fasting_blood_sugar = st.selectbox("Fasting blood sugar > 120 mg/dl (0/1)", [0, 1])
            resting_ecg = st.selectbox("Resting ECG category (0–2)", [0, 1, 2])

        with right:
            max_heart_rate = st.number_input("Maximum heart rate", min_value=99, max_value=162, value=150, step=1)
            exercise_angina = st.selectbox("Exercise-induced angina (0/1)", [0, 1])
            st_depression = st.number_input("ST depression", min_value=0.0, max_value=4.4, value=1.0, step=0.1)
            slope = st.selectbox("Slope of peak exercise ST segment (0–2)", [0, 1, 2])
            major_vessels = st.selectbox("Number of major vessels (0–4)", [0, 1, 2, 3, 4])
            thalassemia = st.selectbox("Thalassemia category (1–3)", [1, 2, 3])

        submitted = st.form_submit_button("Run prediction", type="primary", use_container_width=True)

    if submitted:
        values = [
            age, sex, chest_pain, blood_pressure, cholesterol, fasting_blood_sugar,
            resting_ecg, max_heart_rate, exercise_angina, st_depression,
            slope, major_vessels, thalassemia,
        ]
        try:
            result = predict(model, values)
            st.subheader("Model output")
            if result == 1:
                st.error("The model classified this input as class 1.")
            elif result == 0:
                st.success("The model classified this input as class 0.")
            else:
                st.info(f"The model returned class {result}.")
            st.caption(
                "Class labels are reproduced from the saved educational model. "
                "Their clinical meaning and reliability have not been independently validated."
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    with st.expander("About this project"):
        st.write(
            "This project demonstrates loading a previously trained scikit-learn "
            "classification model, collecting structured inputs, and running model "
            "inference through a Streamlit interface. The repository does not include "
            "a verified training dataset, validation report, or performance assessment."
        )

if __name__ == "__main__":
    main()
