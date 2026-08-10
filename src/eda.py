import pandas as pd

df = pd.read_csv("data/diabetes.csv")

print("===== TARGET DISTRIBUTION =====")
print(df["Outcome"].value_counts())

print("\n===== TARGET PERCENTAGE =====")
print(df["Outcome"].value_counts(normalize=True) * 100)

print("\n===== ZERO VALUES =====")
print((df == 0).sum())

print("\n===== DUPLICATES WITHOUT ID =====")
df_without_id = df.drop(columns=["Id"])
print(df_without_id.duplicated().sum())

print("\n===== MINIMUM VALUES =====")
print(df.min())

print("\n===== MAXIMUM VALUES =====")
print(df.max())

print("\n===== OUTCOME UNIQUE VALUES =====")
print(df["Outcome"].unique())

print("\n===== CORRELATION WITH OUTCOME =====")
correlation = df.corr(numeric_only=True)["Outcome"].sort_values(ascending=False)
print(correlation)

print("\n===== DUPLICATE ANALYSIS =====")

df_without_id = df.drop(columns=["Id"])

duplicate_rows = df_without_id[
    df_without_id.duplicated(keep=False)
]

print("Total duplicate rows:", len(duplicate_rows))

print("\nFirst 20 duplicate records:")
print(duplicate_rows.head(20))

print("\n===== UNIQUE RECORD COUNT WITHOUT ID =====")
print(df_without_id.drop_duplicates().shape)

print("\n===== SAME FEATURES WITH DIFFERENT OUTCOMES =====")

feature_columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

outcome_variations = (
    df.groupby(feature_columns)["Outcome"]
    .nunique()
)

print(
    "Feature combinations having multiple outcomes:",
    (outcome_variations > 1).sum()
)