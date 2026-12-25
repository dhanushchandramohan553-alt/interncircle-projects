from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]  # same order as training
MODEL_PATH = Path(__file__).parent / "model.joblib"
AVERAGE = 0.406  # survival rate among the 714 passengers with a known age
TYPICAL_FARE = {1: 60, 2: 15, 3: 8}  # typical fare per class, used as the slider default

st.set_page_config(page_title="Titanic survival predictor", page_icon="🚢")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Would you have survived the Titanic?")
st.write("Choose a passenger and see what the model estimates.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("model.joblib is missing. Put it in the same folder as app.py.")
    st.stop()
except Exception:
    st.error("The model file could not be loaded. Check the package versions.")
    st.stop()

pclass = st.selectbox("Ticket class", [1, 2, 3], index=2,
                      format_func={1: "1st class", 2: "2nd class", 3: "3rd class"}.get)
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age (years)", 1, 80, 20)
fare = st.slider("Fare paid (pounds)", 0, 520, TYPICAL_FARE[pclass],
                 key=f"fare_{pclass}")

if st.button("Predict", type="primary"):
    if pclass > 1 and fare > 100:
        st.warning("That fare is very unusual for this class, so trust the result less.")
    row = pd.DataFrame([[pclass, int(sex == "female"), age, fare]], columns=FEATURES)
    chance = model.predict_proba(row)[0][1]
    st.metric("Estimated chance of survival", f"{chance:.0%}",
              f"{(chance - AVERAGE) * 100:+.0f} points vs average passenger")
    st.progress(float(chance))

st.caption("Decision tree (depth 4) trained on Titanic passenger data, about 80% "
           "test accuracy. An educational example, not advice.")
