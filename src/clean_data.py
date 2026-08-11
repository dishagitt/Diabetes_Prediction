import pandas as pd

df = pd.read_csv("data/diabetes.csv")

print("Original shape:", df.shape)

# Remove ID
df = df.drop(columns=["Id"])

# Remove duplicates
df = df.drop_duplicates()

print("Cleaned shape:", df.shape)

print("\n===== NULL VALUES =====")
print(df.isnull().sum())

print("\n===== ZERO VALUES =====")
print((df == 0).sum())

print("\n===== TARGET DISTRIBUTION =====")
print(df["Outcome"].value_counts())

print("\n===== TARGET PERCENTAGE =====")
print(df["Outcome"].value_counts(normalize=True) * 100)