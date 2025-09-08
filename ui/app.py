import streamlit as st
import pandas as pd
import numpy as np
import joblib 
import altair as alt
model = joblib.load(r"C:\Users\AliAl\Desktop\Sprints\Heart_Disease_Project\models\finaL_model.pkl")
def user_input_features():
 st.sidebar.header('Input Your Health Data')
 age=st.sidebar.number_input("Age",max_value=100,min_value=1,value=50)
 sex=st.sidebar.selectbox("Sex", ["Male", "Female"])
 cp=st.sidebar.selectbox("Chest Pain Type ", ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
 trestbps=st.sidebar.number_input("Resting Blood Pressure", 80, 200, 120)
 chol=st.sidebar.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
 fbs=st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes","No"])
 restecg=st.sidebar.selectbox("Resting ECG (0-2)", ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"])
 thalach=st.sidebar.number_input("Maximum Heart Rate Achieved", 70, 220, 150)
 exang=st.sidebar.selectbox("Exercise Induced Angina", ["Yes","No"])
 oldpeak=st.sidebar.number_input("ST Depression Induced by Exercise", 0.0, 6.0, 1.0, step=0.1)
 slope=st.sidebar.selectbox("Slope of Peak Exercise ST Segment",["Upsloping", "Flat", "Downsloping"])
 ca=st.sidebar.selectbox("Number of Major Vessels (0-3) Colored by Fluoroscopy", [0,1,2,3])
 thal=st.sidebar.selectbox("Thalassemia ", ["Normal", "Fixed Defect", "Reversible Defect"])

 data={
        'age':age
        ,'sex':1 if sex=='Male' else 0
        ,'cp':{"Typical Angina":0, "Atypical Angina":1, "Non-anginal Pain":2, "Asymptomatic":3}
        ,'trestbps': trestbps
        ,'chol':chol
        ,'fbs':1 if fbs=='Yes' else 0
        ,'restecg':{"Normal":0, "ST-T wave abnormality":1, "Left ventricular hypertrophy":2}
        ,'thalach':thalach
        ,'exang':1 if exang=='Yes' else 0
        ,'oldpeak':oldpeak
        ,'slope':{"Upsloping":0, "Flat":1, "Downsloping":2}
        ,'ca':ca
        ,'thal':{"Normal":0, "Fixed Defect":1, "Reversible Defect":2}
}
 features=pd.DataFrame(data,index=[0])
 return features

  
def main():
 st.set_page_config(
 page_title='Heart Disease Predictor',
 layout='wide',
 initial_sidebar_state='expanded'

 )

with st.container():
 st.title('Heart Disease Predictor')
 st.write("""
    This application aims to predict the risk of heart disease based on various health indicators such as age, blood pressure, cholesterol levels, heart rate, and other vital data.
    
    Users can enter their personal and health information to receive a quick assessment of their likelihood of having heart disease. The app leverages a machine learning model trained on the **Heart Disease UCI Dataset**, with hyperparameter optimization for best performance.
    
    In addition to predictions, the app provides visualizations and insights to help users understand the key factors affecting heart health.
    """)
 
input_df =user_input_features()




# زرار التوقع
if st.button("Predict Heart Disease"):
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)
    outcome_text = prediction[0]
    st.subheader("Prediction Outcome")
    st.markdown(f"**Outcome:** {outcome_text}")

    st.subheader("Prediction Probability")
    st.write(f"Heart Disease: {prediction_proba[0][1]:.2f}")
    st.write(f"Healthy: {prediction_proba[0][0]:.2f}")

    st.subheader("Prediction Probabilities Chart")
    proba_df = pd.DataFrame({
        'Category': ["Healthy","Heart Disease"],
        'Probability': [prediction_proba[0][0], prediction_proba[0][1]]
    })

    colors = alt.Color('Category', scale=alt.Scale(domain=["Healthy","Heart Disease"], range=['#1f77b4','#e63946']))
    chart = alt.Chart(proba_df).mark_bar().encode(
        x='Category',
        y='Probability',
        color=colors
    ).properties(width=500, height=300)

    st.altair_chart(chart, use_container_width=True)

    if __name__ == "__main__":
        main()
