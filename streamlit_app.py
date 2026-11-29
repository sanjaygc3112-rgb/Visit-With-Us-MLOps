import streamlit as st
import pandas as pd
import joblib


# -------------------------------
# Load Model
# -------------------------------

model = joblib.load(
    "model/best_model.pkl"
)


# -------------------------------
# Page Title
# -------------------------------

st.title(
    "Wellness Tourism Package Prediction"
)

st.write(
    "Enter customer details to predict package purchase."
)


# -------------------------------
# User Input
# -------------------------------


Age = st.number_input(
    "Age",
    min_value=18,
    max_value=80,
    value=30
)


TypeofContact = st.selectbox(
    "Type Of Contact",
    [
        "Company Invited",
        "Self Inquiry"
    ]
)


CityTier = st.selectbox(
    "City Tier",
    [1,2,3]
)


Occupation = st.selectbox(
    "Occupation",
    [
        "Salaried",
        "Small Business",
        "Large Business",
        "Free Lancer"
    ]
)


Gender = st.selectbox(
    "Gender",
    [
        "Male",
        "Female"
    ]
)


NumberOfPersonVisiting = st.number_input(
    "Number Of Person Visiting",
    1,
    10,
    2
)


PreferredPropertyStar = st.selectbox(
    "Preferred Property Star",
    [3,4,5]
)


MaritalStatus = st.selectbox(
    "Marital Status",
    [
        "Single",
        "Married",
        "Divorced"
    ]
)


NumberOfTrips = st.number_input(
    "Number Of Trips",
    0,
    20,
    2
)


Passport = st.selectbox(
    "Passport",
    [0,1]
)


OwnCar = st.selectbox(
    "Own Car",
    [0,1]
)


NumberOfChildrenVisiting = st.number_input(
    "Number Of Children Visiting",
    0,
    5,
    0
)


Designation = st.selectbox(
    "Designation",
    [
        "Executive",
        "Manager",
        "Senior Manager",
        "AVP",
        "VP"
    ]
)


MonthlyIncome = st.number_input(
    "Monthly Income",
    10000,
    500000,
    30000
)


PitchSatisfactionScore = st.slider(
    "Pitch Satisfaction Score",
    1,
    5,
    3
)


ProductPitched = st.selectbox(
    "Product Pitched",
    [
        "Basic",
        "Standard",
        "Deluxe",
        "Super Deluxe",
        "King"
    ]
)


NumberOfFollowups = st.slider(
    "Number Of Followups",
    0,
    10,
    2
)


DurationOfPitch = st.number_input(
    "Duration Of Pitch",
    1,
    60,
    20
)



# -------------------------------
# Create DataFrame
# -------------------------------


input_df = pd.DataFrame({

    "Age":[Age],

    "TypeofContact":[TypeofContact],

    "CityTier":[CityTier],

    "Occupation":[Occupation],

    "Gender":[Gender],

    "NumberOfPersonVisiting":[NumberOfPersonVisiting],

    "PreferredPropertyStar":[PreferredPropertyStar],

    "MaritalStatus":[MaritalStatus],

    "NumberOfTrips":[NumberOfTrips],

    "Passport":[Passport],

    "OwnCar":[OwnCar],

    "NumberOfChildrenVisiting":[NumberOfChildrenVisiting],

    "Designation":[Designation],

    "MonthlyIncome":[MonthlyIncome],

    "PitchSatisfactionScore":[PitchSatisfactionScore],

    "ProductPitched":[ProductPitched],

    "NumberOfFollowups":[NumberOfFollowups],

    "DurationOfPitch":[DurationOfPitch]

})


st.subheader(
    "Customer Input"
)

st.dataframe(input_df)



# -------------------------------
# Prediction
# -------------------------------


if st.button("Predict"):


    prediction = model.predict(input_df)


    probability = model.predict_proba(input_df)


    if prediction[0] == 1:

        st.success(
            "Customer is likely to purchase Wellness Tourism Package"
        )

    else:

        st.error(
            "Customer is not likely to purchase Wellness Tourism Package"
        )


    st.write(
        "Purchase Probability:",
        round(probability[0][1]*100,2),
        "%"
    )