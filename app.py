import streamlit as st
import pandas as pd
import joblib

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Crop Disease Prediction",
    page_icon="🌱",
    layout="wide"
)

# ----------------------------
# Custom CSS
# ----------------------------
st.markdown("""
<style>

.main{
    background-color:#f5fff7;
}

.title{
    font-size:40px;
    color:#006400;
    font-weight:bold;
    text-align:center;
}

.subtitle{
    font-size:18px;
    color:gray;
    text-align:center;
}

.stButton>button{
    width:100%;
    background-color:#2E8B57;
    color:white;
    font-size:20px;
    border-radius:12px;
    height:55px;
}

.result{
    background-color:#d4edda;
    padding:20px;
    border-radius:12px;
    font-size:25px;
    color:#155724;
    text-align:center;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------
# Load Model
# ----------------------------
model = joblib.load("Crop_Disease_Prediction.pkl")

# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv("global_crop_disease_risk_prediction_2026_2100.csv")

# ----------------------------
# Title
# ----------------------------
st.markdown("<div class='title'>🌱 Smart Crop Disease Prediction</div>", unsafe_allow_html=True)

st.markdown("<div class='subtitle'>Predict Crop Disease Probability using Machine Learning</div>", unsafe_allow_html=True)

st.write("")

# ----------------------------
# User Inputs
# ----------------------------
col1, col2 = st.columns(2)

with col1:

    country = st.selectbox("Country", sorted(df["country"].unique()))

    region = st.selectbox("Region", sorted(df["region"].unique()))

    continent = st.selectbox("Continent", sorted(df["continent"].unique()))

    climate_zone = st.selectbox("Climate Zone", sorted(df["climate_zone"].unique()))

    season = st.selectbox("Season", sorted(df["season"].unique()))

    crop_type = st.selectbox("Crop Type", sorted(df["crop_type"].unique()))

with col2:

    crop_group = st.selectbox("Crop Group", sorted(df["crop_group"].unique()))

    growth_stage = st.selectbox("Growth Stage", sorted(df["growth_stage"].unique()))

    irrigation_type = st.selectbox("Irrigation Type", sorted(df["irrigation_type"].unique()))

    temperature = st.slider("Temperature (°C)",0.0,50.0,25.0)

    humidity = st.slider("Humidity (%)",0.0,100.0,60.0)

    rainfall = st.slider("Rainfall (mm)",0.0,500.0,100.0)

# ----------------------------
# Create Input DataFrame
# ----------------------------
input_df = pd.DataFrame({

    "country":[country],
    "region":[region],
    "continent":[continent],
    "climate_zone":[climate_zone],
    "season":[season],
    "crop_type":[crop_type],
    "crop_group":[crop_group],
    "growth_stage":[growth_stage],
    "irrigation_type":[irrigation_type],
    "temperature":[temperature],
    "humidity":[humidity],
    "rainfall":[rainfall]

})

# ----------------------------
# One Hot Encoding
# ----------------------------
X = df.drop("disease_probability", axis=1)

X = pd.get_dummies(X)

input_df = pd.get_dummies(input_df)

input_df = input_df.reindex(columns=X.columns, fill_value=0)

# ----------------------------
# Prediction
# ----------------------------
if st.button("🔍 Predict Disease"):

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    st.write("")

    if prediction == 1:

        st.markdown(f"""
        <div class='result'>
        ⚠ High Disease Risk<br><br>
        Probability : {probability:.2%}
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown(f"""
        <div class='result'>
        ✅ Healthy Crop<br><br>
        Probability : {probability:.2%}
        </div>
        """, unsafe_allow_html=True)

# ----------------------------
# Footer
# ----------------------------
st.write("")
st.write("---")
st.caption("Developed using Streamlit | Random Forest | Machine Learning")
