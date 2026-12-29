# Heart Disease Risk Prediction Demo

A small Python web application that loads a previously trained machine-learning model and returns a prediction from user-supplied clinical feature values.

## Purpose
The project demonstrates how a saved classification model can be connected to an interactive interface. It accepts numeric inputs, prepares them for inference, and displays the model's predicted class.

## Technology
Python, Streamlit, NumPy, Pandas, Requests, and a serialized model artifact.

## Repository files
- hd_system_web.py, hd_system_web_app (4).py, and hd_web.py: application variants; review their differences before choosing the intended entry point.
- heartdisease_model.sav: serialized model artifact.
- requirements.txt: Python dependencies.

## Run locally
1. Clone the repository and enter its directory.
2. Create and activate a virtual environment.
3. Install dependencies: python -m pip install -r requirements.txt
4. Run the selected Streamlit application: streamlit run hd_system_web.py

If another script is the maintained entry point, use it after reviewing its implementation.

## Important limitations
This is an educational software demonstration, not a medical device, diagnostic service, or substitute for professional medical assessment. Its predictions must not be used to make healthcare decisions. The repository currently does not document model provenance, dataset licensing, validation methodology, or measured performance; those details should be added only after verification.

## Recommended next steps
- Select and document one canonical application entry point.
- Record the model source, feature order, training process, and evaluation metrics.
- Add input validation and user-facing limitations.
- Pin dependency versions and add tests.

## Topics
python, machine-learning, streamlit, classification, scikit-learn, health-data, model-deployment
