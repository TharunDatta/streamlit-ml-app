from pathlib import Path
import hashlib
import json
import unittest
import shutil
import tempfile
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parent
FEATURES=["pclass","sex","age","fare"]
OPTIONS=[
    ("Enhanced gradient boosting","enhanced_model.joblib","enhanced_model_metadata.json"),
    ("Baseline depth-4 decision tree","model.joblib","model_metadata.json")
]

class TestExplorer(unittest.TestCase):
    def test_both_model_schemas_and_probabilities(self):
        for label,filename,metadata in OPTIONS:
            with self.subTest(model=label):
                meta=json.loads((ROOT/metadata).read_text())
                self.assertEqual(hashlib.sha256((ROOT/filename).read_bytes()).hexdigest(),meta["model_sha256"])
                model=joblib.load(ROOT/filename)
                self.assertEqual(list(model.feature_names_in_),FEATURES)
                row=pd.DataFrame([[1,1,25.,70.]],columns=FEATURES)
                prob=model.predict_proba(row)[0]
                self.assertAlmostEqual(float(prob.sum()),1.)
                self.assertTrue(all(0<=p<=1 for p in prob))

    def predict(self,app,model_label,pclass,sex,age,fare):
        app.selectbox[0].select(model_label).run()
        app.selectbox[1].select(pclass); app.radio[0].set_value(sex)
        app.slider[0].set_value(age); app.slider[1].set_value(fare)
        app.button[0].click().run()
        self.assertEqual(len(app.exception),0)
        return {m.label:m.value for m in app.metric}["Estimated survival probability"]

    def test_app_both_models_match_direct_prediction(self):
        app=AppTest.from_file(str(ROOT/"app.py")).run()
        self.assertEqual(len(app.exception),0)
        self.assertEqual(app.selectbox[0].value,OPTIONS[0][0])
        for label,filename,metadata in OPTIONS:
            with self.subTest(model=label):
                predicted=self.predict(app,label,1,"female",25.,70.)
                row=pd.DataFrame([[1,1,25.,70.]],columns=FEATURES)
                expected=joblib.load(ROOT/filename).predict_proba(row)[0,1]
                self.assertEqual(predicted,f"{expected:.1%}")

    def test_model_changes_with_inputs(self):
        app=AppTest.from_file(str(ROOT/"app.py")).run()
        for label,filename,metadata in OPTIONS:
            first=self.predict(app,label,1,"female",25.,70.)
            second=self.predict(app,label,3,"male",45.,8.)
            self.assertNotEqual(first,second)

    def test_changed_profile_requires_new_prediction(self):
        app=AppTest.from_file(str(ROOT/"app.py")).run()
        self.predict(app,OPTIONS[0][0],1,"female",25.,70.)
        app.slider[0].set_value(35.).run()
        self.assertEqual(len(app.exception),0)
        self.assertNotIn("Estimated survival probability",{m.label for m in app.metric})
        app.button[0].click().run()
        self.assertIn("Estimated survival probability",{m.label for m in app.metric})

    def test_missing_model_error(self):
        with tempfile.TemporaryDirectory() as temp:
            dst=Path(temp)
            shutil.copy2(ROOT/"app.py",dst/"app.py")
            shutil.copy2(ROOT/OPTIONS[0][2],dst/OPTIONS[0][2])
            app=AppTest.from_file(str(dst/"app.py")).run()
            self.assertEqual(len(app.exception),0)
            self.assertTrue(any("missing or incompatible" in e.value for e in app.error))

if __name__=="__main__":
    unittest.main(verbosity=2)
