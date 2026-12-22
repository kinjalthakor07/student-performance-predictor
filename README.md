# Student Performance Predictor

A beginner-friendly Streamlit + machine-learning project. It uses the Mathematics subset of the real UCI Student Performance dataset to estimate whether a student is likely to receive a final grade of at least 10/20 (`G3 >= 10`).

## Files

- `app.py` — full Streamlit application, preprocessing pipeline, model training and evaluation.
- `data/student-mat.csv` — original UCI mathematics-course dataset (395 student records).
- `requirements.txt` — Python dependencies.
- `project_report.pdf` — overview, model evaluation, screenshots and limitations.
- `screenshots/` — screenshots used in the report.

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). The model is trained automatically from the bundled CSV on the first run; no API key or internet connection is needed after setup.

## How it works

1. Reads `data/student-mat.csv` (semicolon-delimited).
2. Creates a binary target: pass when `G3 >= 10`.
3. Uses a stratified 80/20 train/test split (`random_state=42`).
4. One-hot encodes categorical features and fits a scikit-learn Random Forest classifier.
5. Reports accuracy, precision, recall and F1 on the held-out test portion and provides an interactive pass-probability estimate.

Inputs include G1 and G2 (the first and second period grades), absences, study time, previous failures and selected demographic/support attributes. Including G1 and G2 makes the prediction useful after those grades become available; UCI notes that they are strongly correlated with G3.

## Data source and attribution

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Dataset page: https://archive.ics.uci.edu/dataset/320/student+performance. The UCI dataset is licensed CC BY 4.0. The mathematics CSV is included in `data/`.

## Important limitations

This is a classroom demonstration, not an official grading tool or a basis for consequential decisions about students. The source data comes from two Portuguese schools and may not generalize elsewhere. Grades, attendance and support indicators are limited historical proxies; the model can reflect patterns or bias in that sample. G1 and G2 strongly correlate with G3, so the reported performance does not represent prediction before those earlier grades exist. Test metrics on a small held-out sample are uncertain.
