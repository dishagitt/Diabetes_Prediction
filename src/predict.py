import joblib
import pandas as pd


# Load trained pipeline
pipeline = joblib.load("models/diabetes_pipeline.joblib")


# New patient
patient = pd.DataFrame([
    {
        "Pregnancies": 2,
        "Glucose": 148,
        "BloodPressure": 72,
        "SkinThickness": 35,
        "Insulin": 0,
        "BMI": 33.6,
        "DiabetesPedigreeFunction": 0.627,
        "Age": 50
    }
])


# Make prediction
prediction = pipeline.predict(patient)

print("Prediction:", prediction[0])