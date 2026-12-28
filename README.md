# Titanic Survival Explorer — Streamlit ML App

An interactive historical Titanic survival explorer with a responsive navy/teal dashboard, separate passenger and result panels, probability visualization, and visible model evaluation cards. It loads either of the trained Titanic classifier pipelines: the enhanced histogram gradient-boosting classifier (default; 80.4% held-out accuracy) or the baseline depth-4 decision tree (77.7%). It verifies each model hash and feature order, caches the model, validates user input and displays estimated survival probability. No personal information is collected.

## Live demo
[Open the Titanic Survival Explorer](https://tharundatta-titanic-survival-explorer.streamlit.app/) (free Streamlit Community Cloud deployment).

![Live prediction screenshot](live_prediction.png)

The hosted app was verified with the default hypothetical passenger profile, returning a 19.8% estimated survival probability from the enhanced classifier.

## Local run
```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
The app opens an interactive local page. Choose the prediction model and a hypothetical passenger's ticket class, recorded sex, age and fare, then click Predict survival.

## Deploy on Streamlit Community Cloud
1. In Streamlit Community Cloud (https://share.streamlit.io), select this repository and its main branch, and set the main file to `app.py`. Select Python 3.13 in advanced settings to match the tested environment.
2. Deploy and verify predictions on the hosted app.

The hosted application was deployed and tested on Streamlit Community Cloud using Python 3.13.

## Model
Both the original `model.joblib` and `enhanced_model.joblib`, together with their matching metadata files, are exported from the Titanic survival classifier pipeline. If either is retrained, copy its matching model and metadata together. Re-run `python -m unittest -v test_app.py` to test both models. The probability is not calibrated and is not advice. The metrics come from the classifier’s held-out evaluation.
