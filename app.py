import streamlit as st
import joblib
import numpy as np

model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Twitter Bot Detector")

followers = st.number_input("Followers Count", min_value=0)
friends = st.number_input("Friends Count", min_value=0)
favourites = st.number_input("Favourites Count", min_value=0)
statuses = st.number_input("Statuses Count", min_value=0)
tweets_day = st.number_input("Avg Tweets Per Day", min_value=0.0)
age = st.number_input("Account Age (days)", min_value=0)
desc_len = st.number_input("Description Length", min_value=0)

if st.button("Predict"):
    data = np.array([[followers, friends, favourites, statuses, tweets_day, age, desc_len]])
    data = scaler.transform(data)
    pred = model.predict(data)[0]
    if pred == 1:
        st.success("Human Account 👍")
    else:
        st.error("Bot Account 🤖")
