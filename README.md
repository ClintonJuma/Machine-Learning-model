# Heart Disease Classification — Educational Demo

A small Streamlit application that loads a saved scikit-learn-compatible model and returns a classification result from user-entered feature values.

## Purpose

This repository demonstrates how a pre-trained classification model can be connected to a simple Python interface. The app collects 13 numeric inputs, passes them to the saved model, and displays the predicted class.

## Technology

- Python
- Streamlit
- NumPy
- Requests
- Scikit-learn-compatible serialized model

## Main files

- hd_system_web.py: application entry point.
- heartdisease_model.sav: serialized model artifact.
- requirements.txt: Python dependencies.

## Run locally

Use a Python environment compatible with the dependency versions in requirements.txt.

```bash
git clone https://github.com/ClintonJuma/Machine-Learning-model.git
cd Machine-Learning-model
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
streamlit run hd_system_web.py
```

The application downloads the model artifact from this repository if it is not present locally. Only load serialized pickle files from sources you trust: unpickling an untrusted file can execute arbitrary code.

## Limitations and responsible use

This is an educational demonstration, not a medical device, diagnostic service, or substitute for professional medical assessment. Do not use its output to make healthcare decisions.

The repository does not currently document the original dataset, data licence, model training process, feature provenance, independent validation, calibration, or measured performance. Those details must be established before making claims about model quality. No accuracy or clinical performance figures are claimed.

## Topics

python, machine-learning, streamlit, scikit-learn, classification, model-inference, educational-demo
