# Project ko kaise chalayein aur samjhein

## Chalaane ka tareeqa

1. Python 3.10+ install karein.
2. Project folder mein terminal kholkar `pip install -r requirements.txt` chalayein.
3. `streamlit run app.py` chalayein.
4. Browser mein khulne wale form mein values badal kar prediction dekhein.

## Viva/demo mein kya batana hai

- **Problem:** purane student records se final Mathematics grade pass (10/20 ya zyada) hone ki sambhavana estimate karna.
- **Dataset:** UCI Student Performance ka asli Mathematics CSV; is subset mein 395 students hain.
- **Target:** `G3 >= 10` ko Pass maana gaya, warna below-pass.
- **Features:** `G1`, `G2`, study time, past failures, absences aur kuch support/demographic fields.
- **Model:** Random Forest; categorical columns one-hot encoded hain.
- **Evaluation:** stratified 80/20 train-test split; accuracy, precision, recall aur F1 report mein hain.
- **Limit:** `G1`/`G2` final grade `G3` se strongly related hain; prediction un grades ke baad hi meaningful hai. Dataset sirf do Portuguese schools ka hai, isliye ise asli school decisions mein istemal nahi karna chahiye.

Model ki limitations ko chhupayein nahi; evaluation mein dataset source aur limitations batana project ko samajhne ka hissa hai.
