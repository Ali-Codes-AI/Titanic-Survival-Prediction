import streamlit as st
import pandas as pd
import joblib

model = joblib.load("titanic_model.pkl")

st.set_page_config(
    page_title= "Titanic Survival Prediction",
    page_icon = "🚢"
)

st.title("🚢 Titanic Survival Predictor")
st.write(
    "Enter the passenger's details to see if they would survive."
)


pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0)
sibsp = st.number_input("Siblings / Spouses", min_value=0, value=0)
parch = st.number_input("Parents / Children", min_value=0, value=0)
fare = st.number_input("Ticket Fare", min_value=0.0, value=10.0)
embarked = st.selectbox("Embarked", ["S", "C", "Q"])
cabin = st.text_input("Cabin (Optional)", placeholder="Example: C85")
cabin = cabin.strip() if cabin.strip() else None

if st.button("Predict Survival"):

    passenger = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Cabin": cabin,
        "Embarked": embarked
    }])

    prediction = model.predict(passenger)[0]

    if prediction == 1:
        st.success("🎉 Passenger Survived!")
    else:
        st.error("Passenger Did Not Survive.")

    probability = model.predict_proba(passenger)[0][1]

    st.write(f"Survival Probability: {probability:.2%}")
