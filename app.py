from pathlib import Path
import hashlib
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_OPTIONS = {
    "Enhanced gradient boosting": ("enhanced_model.joblib", "enhanced_model_metadata.json"),
    "Baseline depth-4 decision tree": ("model.joblib", "model_metadata.json"),
}
st.set_page_config(page_title="Titanic Survival Explorer", page_icon="🚢", layout="wide", initial_sidebar_state="collapsed")
# Hide Streamlit's development-only deployment control, including on hosted apps.
theme = ROOT / "theme.css"
if theme.is_file():
    st.html(f"<style>{theme.read_text(encoding='utf-8')}</style>")
else:
    st.html('<style>[data-testid="stAppDeployButton"],[data-testid="stDeployButton"]{display:none!important}</style>')
st.html("""
<section class="titanic-hero">
<div class="hero-copy"><h1>Titanic Survival Explorer</h1><p>Explore how passenger characteristics influence machine-learning estimates of survival aboard the Titanic.</p></div>
<div class="hero-dataset"><strong>891</strong><span>historical passenger records</span></div>
</section>
""")

@st.cache_resource
def load_model(root_path, model_filename, metadata_filename, metadata_version):
    root = Path(root_path)
    model_path, metadata_path = root / model_filename, root / metadata_filename
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if meta.get("features") != FEATURES:
        raise ValueError("Unexpected model feature order.")
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != meta.get("model_sha256"):
        raise ValueError("Model checksum mismatch.")
    model = joblib.load(model_path)
    if list(model.feature_names_in_) != FEATURES or list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected model input/output schema.")
    return model, meta

left, right = st.columns([1.1, 1], gap="medium")
with left, st.container(border=True, key="passenger_panel"):
    st.html('<div class="panel-heading">Passenger profile</div><p class="panel-subtitle">Set the historical details for a hypothetical passenger.</p>')
    selection = st.selectbox("Prediction model", list(MODEL_OPTIONS), help="Compare gradient boosting with the baseline decision tree.")
    model_filename, metadata_filename = MODEL_OPTIONS[selection]
    try:
        metadata_version = hashlib.sha256((ROOT / metadata_filename).read_bytes()).hexdigest()
        model, meta = load_model(str(ROOT), model_filename, metadata_filename, metadata_version)
    except (FileNotFoundError, ValueError, OSError, KeyError):
        st.error("The trained model is missing or incompatible. Copy the selected model and its matching metadata from the Titanic Survival Classifier repository's outputs folder, then reload.")
        st.stop()
    except Exception:
        st.error("The model could not be loaded. Verify the package versions in requirements.txt.")
        st.stop()
    st.html('<hr class="section-rule">')
    a,b = st.columns(2, gap="medium")
    with a:
        pclass=st.selectbox("Ticket class", options=[1,2,3], format_func=lambda p:{1:"First class",2:"Second class",3:"Third class"}[p], index=2)
    with b:
        sex=st.radio("Recorded sex", ["female","male"], format_func=str.capitalize, horizontal=True, index=1)
    age=st.slider("Age (years)",min_value=0.42,max_value=80.0,value=30.0,step=.5)
    fare=st.slider("Fare paid (historical pounds)",min_value=0.0,max_value=512.33,value=30.0,step=.5)
    clicked=st.button("Predict survival",type="primary",width="stretch")
    st.caption("No personal information is collected. These inputs describe a hypothetical historical record.")

signature = (selection, pclass, sex, float(age), float(fare))
if clicked:
    st.session_state.pop("last_prediction", None)
    if pclass not in [1,2,3] or sex not in ["male","female"] or not .42 <= age <= 80 or not 0 <= fare <= 512.33:
        st.warning("Please enter a valid ticket class, recorded sex, age and fare.")
    else:
        row=pd.DataFrame([[pclass,1 if sex=="female" else 0,float(age),float(fare)]],columns=FEATURES)
        try:
            chance=float(model.predict_proba(row)[0,1])
            predicted=int(model.predict(row)[0])
            if not 0<=chance<=1:
                raise ValueError("Invalid prediction output.")
            st.session_state.last_prediction=(signature,chance,predicted)
        except Exception:
            st.error("The model could not calculate a valid prediction. Verify the saved model and inputs.")

with right, st.container(border=True,key="result_panel"):
    st.html('<div class="panel-heading">Survival estimate</div><p class="panel-subtitle">Prediction from the selected trained model.</p>')
    last=st.session_state.get("last_prediction")
    if last is None or last[0]!=signature:
        title="Ready to predict" if last is None else "Profile updated"
        message="Adjust the passenger profile, then select Predict survival." if last is None else "Generate a new prediction for the updated inputs."
        st.html(f'<div class="result-empty"><span class="empty-orbit" aria-hidden="true">↗</span><strong>{title}</strong><p>{message}</p></div>')
    else:
        _,chance,predicted=last
        with st.container(key="prediction_result"):
            st.metric("Estimated survival probability",f"{chance:.1%}")
            st.progress(chance)
            st.html(f'<div class="probability-labels"><span>Survival {chance:.1%}</span><span>Non-survival {1-chance:.1%}</span></div>')
            style,label=("yes","Survived") if predicted else ("no","Did not survive")
            st.html(f'<div class="result-outcome {style}">Model classification: {label}</div>')
            st.caption("A model estimate, not a calibrated guarantee or a finding about a particular person.")
    st.html('<hr class="section-rule"><div class="panel-heading" style="font-size:.94rem">Selected model evaluation</div>')
    c,d=st.columns(2,gap="small")
    c.metric("Held-out accuracy",f"{meta['test_accuracy']:.1%}",border=True)
    d.metric("Majority baseline",f"{meta['baseline_accuracy']:.1%}",border=True)
    st.caption(f"Evaluated on {meta['test_rows']} held-out passenger records.")

with st.expander("Model performance and limitations"):
    if "tree_max_depth" in meta:
        st.write(f"Depth-{meta['tree_max_depth']} decision tree trained on {meta['training_rows']} passenger records. Median imputation is included.")
    else:
        c,d=st.columns(2,gap="small")
        c.metric("Mean cross-validation accuracy",f"{meta['mean_cv_accuracy']:.1%}",border=True)
        d.metric("Original tree accuracy",f"{meta['original_tree_test_accuracy']:.1%}",border=True)
        st.write(f"Histogram gradient boosting selected from {meta['configurations_evaluated']} configurations via repeated cross-validation on {meta['training_rows']} records.")
    matrix=pd.DataFrame(meta["confusion_matrix"],index=["Actual non-survivor","Actual survivor"],columns=["Predicted non-survivor","Predicted survivor"])
    st.dataframe(matrix,width="stretch")
    st.caption("Historical learning exercise. The dataset is incomplete, associations are not causal, and predictions should not be interpreted as advice.")
