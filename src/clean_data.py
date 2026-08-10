import pandas as pd

# Load dataset
df = pd.read_csv("data/diabetes.csv")

print("Original shape:", df.shape)

# Remove ID because it is not a predictive feature
df = df.drop(columns=["Id"])

print("After removing Id:", df.shape)

# Remove exact duplicate feature/target records
df = df.drop_duplicates()

print("After removing duplicates:", df.shape)

print("\n===== TARGET DISTRIBUTION AFTER DEDUPLICATION =====")
print(df["Outcome"].value_counts())

print("\n===== TARGET PERCENTAGE AFTER DEDUPLICATION =====")
print(df["Outcome"].value_counts(normalize=True) * 100)