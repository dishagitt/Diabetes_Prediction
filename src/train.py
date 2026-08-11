import joblib

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocessing import ZeroToNaNTransformer


# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/diabetes.csv")


# ==========================================
# 2. STRUCTURAL CLEANING
# ==========================================

df = df.drop(columns=["Id"])
df = df.drop_duplicates()


# ==========================================
# 3. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["Outcome"])
y = df["Outcome"]


# ==========================================
# 4. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 5. COLUMNS WHERE ZERO MEANS MISSING
# ==========================================

zero_as_missing = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]


# ==========================================
# 6. BUILD PIPELINE
# ==========================================

pipeline = Pipeline([
    (
        "zero_to_nan",
        ZeroToNaNTransformer(zero_as_missing)
    ),
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    ),
    (
        "model",
        LogisticRegression(random_state=42)
    )
])


# ==========================================
# 7. TRAIN PIPELINE
# ==========================================

pipeline.fit(X_train, y_train)


# save it to disk
joblib.dump(pipeline, "models/diabetes_pipeline.joblib")

print("\n===== MODEL SAVED =====")
print("models/diabetes_pipeline.joblib")

# ==========================================
# 8. PREDICT
# ==========================================

y_pred = pipeline.predict(X_test)


# ==========================================
# 9. EVALUATE
# ==========================================

print("\n===== MODEL ACCURACY =====")
print(accuracy_score(y_test, y_pred))


print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))


print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))