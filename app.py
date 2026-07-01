import streamlit as st
import numpy as np
import pandas as pd
import pickle

st.title("Real Estate Price Prediction App")

df = pd.read_csv("cleaned_data.csv")
model = pickle.load(open("model.pkl","rb"))

building_construction_year = st.sidebar.number_input("Building Construction Year",min_value=1700,max_value=2030,value=2020)
building_total_floors = st.sidebar.number_input("Building Total Floors",min_value=1,value=5)
apartment_floor = st.sidebar.number_input("Apartment Floor",min_value=0,value=2)
apartment_rooms = st.sidebar.number_input("Apartment Rooms",min_value=1,value=2)
apartment_bedrooms = st.sidebar.number_input("Apartment Bedrooms",min_value=1,value=2)
apartment_bathrooms = st.sidebar.number_input("Apartment Bathrooms",min_value=1,value=1)
apartment_total_area = st.sidebar.number_input("Apartment Total Area (m²)",min_value=1.0,value=100.0)
apartment_living_area = st.sidebar.number_input("Apartment Living Area (m²)",min_value=1.0,value=80.0)

country = st.sidebar.selectbox("Country",sorted(df["country"].unique()))

if st.button("Predict Price"):

    input_df = pd.DataFrame({
        "building_construction_year":[building_construction_year],
        "building_total_floors":[building_total_floors],
        "apartment_floor":[apartment_floor],
        "apartment_rooms":[apartment_rooms],
        "apartment_bedrooms":[apartment_bedrooms],
        "apartment_bathrooms":[apartment_bathrooms],
        "apartment_total_area":[apartment_total_area],
        "apartment_living_area":[apartment_living_area]
    })

    country_columns = [
        "country_Austria",
        "country_Belarus",
        "country_Croatia",
        "country_Cyprus",
        "country_Czech Republic",
        "country_Finland",
        "country_Georgia",
        "country_Greece",
        "country_Hungary",
        "country_Indonesia",
        "country_Italy",
        "country_Latvia",
        "country_Lithuania",
        "country_Montenegro",
        "country_Northern Cyprus",
        "country_Poland",
        "country_Portugal",
        "country_Russia",
        "country_Serbia",
        "country_Spain",
        "country_Thailand",
        "country_Turkey",
        "country_UAE",
        "country_Uzbekistan"
    ]

    for col in country_columns:
        input_df[col] = 0

    if country != "Armenia":
        input_df["country_" + country] = 1

    input_df = input_df.reindex(columns=model.feature_names_in_,fill_value=0)

    prediction = model.predict(input_df)

    st.success(f"Predicted Price : ${prediction[0]:,.2f}")