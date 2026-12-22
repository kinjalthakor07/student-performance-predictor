from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student-mat.csv"
TARGET = "passed"
NUMERIC = ["age", "Medu", "Fedu", "studytime", "failures", "absences", "G1", "G2"]
CATEGORICAL = ["sex", "address", "schoolsup", "famsup", "paid", "activities", "higher", "internet"]
FEATURES = NUMERIC + CATEGORICAL

st.set_page_config(page_title="Student Performance Predictor", page_icon="📘", layout="wide")

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, sep=";")
    # UCI defines a passing grade as at least 10 out of 20 for this demo.
    df[TARGET] = (df["G3"] >= 10).astype(int)
    return df

@st.cache_resource
def train_model():
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]
    categorical_pipeline = OneHotEncoder(handle_unknown="ignore")
    prep = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", categorical_pipeline, CATEGORICAL),
    ])
    pipeline = Pipeline([
        ("preprocess", prep),
        ("classifier", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            random_state=42, n_jobs=-1,
        )),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "confusion": confusion_matrix(y_test, predictions, labels=[0, 1]),
        "test_size": len(y_test),
    }
    return pipeline, metrics

st.title("Student Performance Predictor")
st.caption("A classroom project that estimates pass likelihood from historical student records.")

try:
    data = load_data()
    model, metrics = train_model()
except Exception as exc:
    st.error(f"Could not load or train the model: {exc}")
    st.stop()

with st.sidebar:
    st.header("Student profile")
    st.write("Enter a profile to estimate the likelihood of a final grade of 10/20 or higher.")
    g1 = st.slider("First-period grade (G1 / 20)", 0, 20, 10)
    g2 = st.slider("Second-period grade (G2 / 20)", 0, 20, 11)
    studytime = st.select_slider("Weekly study time", options=[1, 2, 3, 4], value=2,
        format_func=lambda x: {1: "< 2 hours", 2: "2–5 hours", 3: "5–10 hours", 4: "> 10 hours"}[x])
    failures = st.select_slider("Past class failures", options=[0, 1, 2, 3], value=0)
    absences = st.slider("School absences", 0, 30, 4)
    age = st.slider("Age", 15, 22, 17)
    sex = st.selectbox("Sex (as recorded in source data)", ["F", "M"])
    address = st.selectbox("Home address", ["U", "R"], format_func=lambda x: "Urban" if x == "U" else "Rural")
    medu = st.select_slider("Mother's education (0–4)", options=[0, 1, 2, 3, 4], value=2)
    fedu = st.select_slider("Father's education (0–4)", options=[0, 1, 2, 3, 4], value=2)
    schoolsup = st.selectbox("Extra school support", ["no", "yes"])
    famsup = st.selectbox("Family educational support", ["yes", "no"])
    paid = st.selectbox("Paid subject classes", ["no", "yes"])
    activities = st.selectbox("Extracurricular activities", ["yes", "no"])
    higher = st.selectbox("Plans for higher education", ["yes", "no"])
    internet = st.selectbox("Internet at home", ["yes", "no"])

sample = pd.DataFrame([{
    "age": age, "Medu": medu, "Fedu": fedu, "studytime": studytime,
    "failures": failures, "absences": absences, "G1": g1, "G2": g2,
    "sex": sex, "address": address, "schoolsup": schoolsup,
    "famsup": famsup, "paid": paid, "activities": activities,
    "higher": higher, "internet": internet,
}], columns=FEATURES)
probability = float(model.predict_proba(sample)[0][list(model.classes_).index(1)])
passed = probability >= 0.5

left, right = st.columns([1.2, 1])
with left:
    st.subheader("Prediction")
    st.metric("Estimated pass probability", f"{probability:.0%}")
    if passed:
        st.success("Model estimate: likely to pass (grade ≥ 10/20).")
    else:
        st.warning("Model estimate: may need additional support.")
    st.progress(probability)
    st.caption("This is a learning demonstration, not an official assessment or a decision about a real student.")
with right:
    st.subheader("About this model")
    st.write("A Random Forest classifier is trained from the UCI Mathematics-course records. The first two term grades are included because this demo estimates the final outcome after those grades are available.")
    st.write("**Rows:** 395  ·  **Inputs:** 16  ·  **Target:** G3 ≥ 10/20")

st.divider()
st.subheader("Held-out test results")
cols = st.columns(4)
for col, label, key in zip(cols, ["Accuracy", "Precision", "Recall", "F1 score"], ["accuracy", "precision", "recall", "f1"]):
    col.metric(label, f"{metrics[key]:.1%}")
st.caption(f"Metrics are from a stratified 80/20 hold-out split ({metrics['test_size']} test records, random seed 42).")

with st.expander("See confusion matrix and dataset notes"):
    cm = metrics["confusion"]
    st.write("Rows are actual outcomes; columns are model predictions. 0 = below 10/20, 1 = at least 10/20.")
    st.dataframe(pd.DataFrame(cm, index=["Actual: below 10", "Actual: pass"], columns=["Predicted: below 10", "Predicted: pass"]))
    st.write("Source: UCI Machine Learning Repository, Student Performance (Mathematics subset). The data covers students from two Portuguese schools; results may not generalize to other schools or populations.")

st.caption("Dataset: Cortez (2008), UCI Machine Learning Repository, DOI: 10.24432/C5TG7T. For project demonstration only.")
