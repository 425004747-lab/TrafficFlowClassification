import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 250)

df = pd.read_csv("Traffic.csv")

print("=== 1. FIRST FIVE RECORDS ===")
print(df.head())

print("\n=== 2. DATASET DIMENSIONS ===")
print(df.shape)

print("\n=== 3. COLUMN NAMES AND DATA TYPES ===")
df.info()

print("\n=== 4. SUMMARY STATISTICS ===")
print(df.describe())

print("\n=== 5. MISSING-VALUE COUNT ===")
print(df.isnull().sum())