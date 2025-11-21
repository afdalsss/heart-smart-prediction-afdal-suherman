import streamlit as st
import pandas as pd
import joblib

scaler = joblib.load("scaler.pkl")
model_rf = joblib.load("model_rf.pkl")
model_svm = joblib.load("model_svm.pkl")
model_voting = joblib.load("model_voting.pkl")

st.title("❤️ Heart Disease Smart Prediction (>90% Akurasi)")
st.write("Aplikasi ini menggunakan 2 Algoritma + Voting Model")

age = st.number_input("Age")
chol = st.number_input("Cholesterol")
thalach = st.number_input("Maximum Heart Rate")
cp = st.selectbox("Chest Pain Type", [0,1,2,3])
trestbps = st.number_input("Resting Blood Pressure")

if st.button("Prediksi"):
    data = [[age, cp, trestbps, chol, thalach]]
    data = scaler.transform(data)

    st.write("### Pilih Model")
    model_choice = st.selectbox("Model:", ["Random Forest", "SVM", "Voting"])

    if model_choice == "Random Forest":
        pred = model_rf.predict(data)[0]
    elif model_choice == "SVM":
        pred = model_svm.predict(data)[0]
    else:
        pred = model_voting.predict(data)[0]

    st.success("Hasil Prediksi: " + ("Punya Risiko" if pred==1 else "Normal"))
