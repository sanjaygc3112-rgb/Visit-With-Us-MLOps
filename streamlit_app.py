import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Wellness Tourism Package Prediction",
    layout="wide"
)

# Compact spacing so all inputs, button, and prediction fit on one screen
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 3rem;
            padding-bottom: 1rem;
        }
        div[data-testid="stVerticalBlock"] > div {
            gap: 0.4rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load("model/best_model.pkl")


model = load_model()

st.markdown("### Wellness Tourism Package Prediction")
st.caption("Enter customer details below and click Predict to check purchase likelihood.")

# -------------------------------
# Single-Screen 4-Column Inputs
# -------------------------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    Age = st.number_input("Age", min_value=18, max_value=80, value=30)
    Occupation = st.selectbox(
        "Occupation",
        ["Salaried", "Small Business", "Large Business", "Free Lancer"]
    )
    Passport = st.selectbox("Passport", [0, 1])
    NumberOfChildrenVisiting = st.number_input("Children Visiting", 0, 5, 0)
    NumberOfFollowups = st.slider("Number Of Followups", 0, 10, 2)

with col2:
    Gender = st.selectbox("Gender", ["Male", "Female"])
    Designation = st.selectbox(
        "Designation",
        ["Executive", "Manager", "Senior Manager", "AVP", "VP"]
    )
    OwnCar = st.selectbox("Own Car", [0, 1])
    TypeofContact = st.selectbox(
        "Type Of Contact",
        ["Company Invited", "Self Enquiry"]
    )
    DurationOfPitch = st.number_input("Duration Of Pitch (min)", 1, 60, 20)

with col3:
    MaritalStatus = st.selectbox(
        "Marital Status",
        ["Single", "Married", "Divorced", "Unmarried"]
    )
    MonthlyIncome = st.number_input("Monthly Income", 10000, 500000, 30000)
    NumberOfTrips = st.number_input("Number Of Trips", 0, 20, 2)
    ProductPitched = st.selectbox(
        "Product Pitched",
        ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"]
    )

with col4:
    CityTier = st.selectbox("City Tier", [1, 2, 3])
    NumberOfPersonVisiting = st.number_input("Persons Visiting", 1, 10, 2)
    PreferredPropertyStar = st.selectbox("Preferred Hotel Star", [3, 4, 5])
    PitchSatisfactionScore = st.slider("Pitch Satisfaction Score", 1, 5, 3)

# -------------------------------
# Create DataFrame
# -------------------------------
input_df = pd.DataFrame({
    "Age": [Age],
    "TypeofContact": [TypeofContact],
    "CityTier": [CityTier],
    "Occupation": [Occupation],
    "Gender": [Gender],
    "NumberOfPersonVisiting": [NumberOfPersonVisiting],
    "PreferredPropertyStar": [PreferredPropertyStar],
    "MaritalStatus": [MaritalStatus],
    "NumberOfTrips": [NumberOfTrips],
    "Passport": [Passport],
    "OwnCar": [OwnCar],
    "NumberOfChildrenVisiting": [NumberOfChildrenVisiting],
    "Designation": [Designation],
    "MonthlyIncome": [MonthlyIncome],
    "PitchSatisfactionScore": [PitchSatisfactionScore],
    "ProductPitched": [ProductPitched],
    "NumberOfFollowups": [NumberOfFollowups],
    "DurationOfPitch": [DurationOfPitch],
})

# -------------------------------
# Action & Prediction Output Bar
# -------------------------------
btn_col, res_col, exp_col = st.columns([1, 2, 1])

with btn_col:
    predict_clicked = st.button("Predict", type="primary", use_container_width=True)

with res_col:
    if predict_clicked:
        prediction = model.predict(input_df)
        probability = model.predict_proba(input_df)
        prob_pct = round(probability[0][1] * 100, 2)

        if prediction[0] == 1:
            st.success(f"Likely to purchase Wellness Tourism Package ({prob_pct}% probability)")
        else:
            st.error(f"Not likely to purchase Wellness Tourism Package ({prob_pct}% probability)")

with exp_col:
    with st.expander("View Input Data"):
        st.dataframe(input_df, hide_index=True)
