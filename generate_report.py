from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "student-mat.csv"
OUT = ROOT / "project_report.pdf"
IMGDIR = ROOT / "screenshots"
NUMERIC = ["age", "Medu", "Fedu", "studytime", "failures", "absences", "G1", "G2"]
CATEGORICAL = ["sex", "address", "schoolsup", "famsup", "paid", "activities", "higher", "internet"]
FEATURES = NUMERIC + CATEGORICAL

# Reproduce the exact split/model used by app.py for report metrics.
df = pd.read_csv(DATA, sep=";")
df["passed"] = (df["G3"] >= 10).astype(int)
X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df["passed"], test_size=0.20, random_state=42, stratify=df["passed"])
prep = ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
model = Pipeline([("preprocess", prep), ("classifier", RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1))])
model.fit(X_train, y_train)
pred = model.predict(X_test)
metrics = [accuracy_score(y_test, pred), precision_score(y_test, pred), recall_score(y_test, pred), f1_score(y_test, pred)]
cm = confusion_matrix(y_test, pred, labels=[0, 1])

plt.figure(figsize=(7.2, 3.5))
plt.hist(df["G3"], bins=range(0, 22, 2), color="#2c6e9b", edgecolor="white")
plt.axvline(10, color="#df6b43", linestyle="--", linewidth=2, label="Pass threshold: 10/20")
plt.title("Distribution of final mathematics grades (G3)")
plt.xlabel("Final grade / 20")
plt.ylabel("Number of students")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(IMGDIR / "grade_distribution.png", dpi=160)
plt.close()

plt.figure(figsize=(4.1, 3.5))
plt.imshow(cm, cmap="Blues")
plt.title("Held-out test confusion matrix")
plt.xticks([0,1], ["Below pass", "Pass"])
plt.yticks([0,1], ["Below pass", "Pass"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i,j]), ha="center", va="center", color="white" if cm[i,j] > cm.max()/2 else "#1f2937", fontsize=13)
plt.tight_layout()
plt.savefig(IMGDIR / "confusion_matrix.png", dpi=160)
plt.close()

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleCenter", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#163a5a"), fontSize=23, leading=28, spaceAfter=8))
styles.add(ParagraphStyle(name="Subtitle", parent=styles["Normal"], alignment=TA_CENTER, textColor=colors.HexColor("#526579"), fontSize=10, leading=14, spaceAfter=14))
styles.add(ParagraphStyle(name="H2Blue", parent=styles["Heading2"], textColor=colors.HexColor("#1d5d85"), fontSize=14, leading=18, spaceBefore=8, spaceAfter=6))
styles.add(ParagraphStyle(name="BodyTight", parent=styles["BodyText"], fontSize=9.3, leading=13.3, spaceAfter=6))
styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8, leading=10, textColor=colors.HexColor("#526579"), spaceAfter=5))

story = []
story += [Paragraph("Student Performance Predictor", styles["TitleCenter"]), Paragraph("AI / Machine Learning Project Report", styles["Subtitle"])]
story += [Paragraph("1. Project overview", styles["H2Blue"]), Paragraph("This project demonstrates a supervised machine-learning application that estimates whether a student in the UCI Mathematics-course dataset is likely to reach a final grade of at least 10 out of 20. A Streamlit interface accepts a student profile and displays an estimated pass probability, with model performance shown separately on held-out test data.", styles["BodyTight"])]
story += [Paragraph("2. Dataset", styles["H2Blue"]), Paragraph("The project uses the real Mathematics subset (`student-mat.csv`) from the UCI Student Performance dataset. The source table has 395 records and 33 columns (30 student attributes plus period grades G1, G2 and final grade G3); no missing values are reported by UCI. The binary target is derived as pass = G3 ≥ 10. Features include prior grades, study time, previous failures, absences and selected student/support attributes.", styles["BodyTight"])]
story.append(Image(str(IMGDIR / "grade_distribution.png"), width=158*mm, height=77*mm))
story += [Paragraph("Figure 1. Distribution of final grades in the mathematics subset. The dashed line marks the project's pass threshold.", styles["SmallNote"]), Paragraph("3. Method", styles["H2Blue"]), Paragraph("The application creates a stratified 80/20 train/test split with random_state=42. A scikit-learn Pipeline passes numeric fields through, one-hot encodes categorical fields, and fits a Random Forest classifier (300 trees, minimum leaf size 2, balanced class weights). The same pipeline is retrained from the included CSV when the app starts. The first two term grades (G1 and G2) are intentionally included, as the app represents a forecast made after these grades are known.", styles["BodyTight"])]
story.append(PageBreak())
story += [Paragraph("4. Model evaluation", styles["H2Blue"]), Paragraph("The table reports standard classification metrics on the 79 records in the stratified held-out test set. Precision and recall refer to the positive/pass class. Values can vary if the split, features or model settings are changed.", styles["BodyTight"])]
metric_table = Table([["Metric", "Held-out test result"], ["Accuracy", f"{metrics[0]:.1%}"], ["Precision (pass)", f"{metrics[1]:.1%}"], ["Recall (pass)", f"{metrics[2]:.1%}"], ["F1 score (pass)", f"{metrics[3]:.1%}"]], colWidths=[75*mm, 65*mm])
metric_table.setStyle(TableStyle([("BACKGROUND", (0,0),(-1,0), colors.HexColor("#163a5a")), ("TEXTCOLOR", (0,0),(-1,0), colors.white), ("FONTNAME", (0,0),(-1,0), "Helvetica-Bold"), ("GRID", (0,0),(-1,-1), .4, colors.HexColor("#b8c6d1")), ("ROWBACKGROUNDS", (0,1),(-1,-1), [colors.white, colors.HexColor("#eef4f7")]), ("FONTSIZE", (0,0),(-1,-1), 9), ("TOPPADDING", (0,0),(-1,-1), 7), ("BOTTOMPADDING", (0,0),(-1,-1), 7)]))
story += [metric_table, Spacer(1, 5*mm), Image(str(IMGDIR / "confusion_matrix.png"), width=95*mm, height=81*mm), Paragraph("Figure 2. Confusion matrix for the held-out test data (actual outcomes by predicted outcomes).", styles["SmallNote"]), PageBreak(), Paragraph("5. Application screenshot", styles["H2Blue"])]
shot = IMGDIR / "app_prediction.png"
if shot.exists():
    story.append(Image(str(shot), width=165*mm, height=92*mm))
    story.append(Paragraph("Figure 3. Running Streamlit application with a sample student profile and prediction.", styles["SmallNote"]))
story += [Paragraph("6. How to run", styles["H2Blue"]), Paragraph("Install the libraries listed in requirements.txt, then run `streamlit run app.py` from the project folder. The app reads the bundled data/student-mat.csv, trains the model locally, and opens a browser-based form. No external API is needed.", styles["BodyTight"]), Paragraph("7. Limitations and responsible use", styles["H2Blue"]), Paragraph("This is an educational prototype, not an official assessment tool and not appropriate for high-impact decisions about an individual student. UCI notes that G1 and G2 have a strong correlation with G3; consequently, these test metrics should not be interpreted as evidence that final outcomes can be forecast accurately before earlier grades are available. The dataset is relatively small and comes from two Portuguese schools, so performance may not generalize to other schools, countries or student populations. Historical patterns can encode bias, and probabilities are not guarantees. A teacher should consider context and provide supportive, non-punitive interventions.", styles["BodyTight"]), Paragraph("8. Source and attribution", styles["H2Blue"]), Paragraph("Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Dataset page: https://archive.ics.uci.edu/dataset/320/student+performance. The dataset is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). Retrieved for this project on 22 December 2026.", styles["BodyTight"]), Paragraph("Files included: app.py, data/student-mat.csv, requirements.txt, README.md and screenshots. The user interface is a demonstration view; the model is retrained locally from the attributed source data.", styles["SmallNote"])]

def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#d7e1e8"))
    canvas.line(18*mm, 14*mm, 192*mm, 14*mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#526579"))
    canvas.drawString(18*mm, 9*mm, "Student Performance Predictor | Classroom project")
    canvas.drawRightString(192*mm, 9*mm, f"Page {doc.page}")
    canvas.restoreState()

doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=16*mm, bottomMargin=20*mm, title="Student Performance Predictor - Project Report", author="Student Project")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"Created {OUT}; metrics={metrics}; confusion_matrix={cm.tolist()}")
