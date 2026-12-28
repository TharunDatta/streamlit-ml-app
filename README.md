# Project 05 — Streamlit Interactive ML Web App

An interactive historical Titanic survival explorer with a responsive navy/teal dashboard, separate passenger and result panels, probability visualization, and visible model evaluation cards. It loads either of Project 04's exact saved pipelines: the enhanced histogram gradient-boosting classifier (default; 80.4% held-out accuracy) or the required depth-4 decision tree (77.7%). It verifies each model hash and feature order, caches the model, validates user input and displays estimated survival probability. No personal information is collected.

## Local run
```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
The app opens an interactive local page. Choose the prediction model and a hypothetical passenger's ticket class, recorded sex, age and fare, then click Predict survival.

## Deploy (external step)
1. Push the contents of this standalone app folder to its own GitHub repository.
2. In Streamlit Community Cloud (https://share.streamlit.io), select your repository and branch, and set the main file to `app.py`. Select Python 3.13 in advanced settings to match the tested environment.
3. Deploy, verify the public URL on another device, and capture a real prediction screenshot.
4. Submit the deployed URL, GitHub URL and screenshot to InternCircle after reviewing the app. This repository has not been published or submitted.

## Model
Both the original `model.joblib` and `enhanced_model.joblib`, together with their matching metadata files, are copied byte-for-byte from Project 04. If either is retrained, copy its matching model and metadata together. Re-run `python -m unittest -v test_app.py` to test both models. The probability is not calibrated and is not advice. Project 04 is the source of the evaluation metrics.
