# Heart Disease Classification — Educational Demo

A small Streamlit application that loads the saved scikit-learn model included in this repository and returns a classification output from 13 user-entered feature values.

## Purpose

This project demonstrates connecting a previously trained classification model to an interactive Python interface. The user enters the same feature fields and value ranges as the original class-session application, then selects **Run prediction** to see the model's output.

## Technology

- Python 3.11
- Streamlit
- NumPy
- Scikit-learn-compatible serialized model

## Main files

- `hd_system_web.py`: Streamlit application and prediction interface.
- `heartdisease_model.sav`: saved model artifact.
- `requirements.txt`: pinned runtime dependencies.
- `.python-version`: Python version used for deployment.

## Run locally

```bash
git clone https://github.com/ClintonJuma/Machine-Learning-model.git
cd Machine-Learning-model
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
streamlit run hd_system_web.py
```

The model file must remain beside `hd_system_web.py`. Only load serialized pickle files from sources you trust: unpickling an untrusted file can execute arbitrary code.

## Deployment

The application is configured as a Streamlit web service on Render. The deployment uses:

- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run hd_system_web.py --server.port $PORT --server.address 0.0.0.0`

## Limitations and responsible use

This is a class-session educational demonstration, not a medical device, diagnostic service, or substitute for professional medical assessment. Do not use its output to make healthcare decisions.

The repository does not currently document the original dataset, data licence, training procedure, feature provenance, independent validation, calibration, or measured performance. Those details must be established before making claims about model quality. No accuracy or clinical performance figures are claimed.

## Topics

python, machine-learning, streamlit, scikit-learn, classification, model-inference, educational-demo
