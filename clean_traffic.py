
import pandas as pd
import numpy as np

df = pd.read_csv("Traffic.csv")

print("Original Dataset:", df.shape)

numeric_columns = [
    "CarCount",
    "BikeCount",
    "BusCount",
    "TruckCount",
    "Total"
]

categorical_columns = [
    "Time",
    "Date",
    "Day of the week",
    "Traffic Situation"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df.loc[df[column] < 0, column] = np.nan

for column in numeric_columns:
    median_value = df[column].median()
    df[column] = df[column].fillna(median_value)

for column in categorical_columns:
    df[column] = df[column].astype("string").str.strip()

    if df[column].isna().any():
        mode_value = df[column].mode()[0]
        df[column] = df[column].fillna(mode_value)

df["Total"] = (
    df["CarCount"]
    + df["BikeCount"]
    + df["BusCount"]
    + df["TruckCount"]
)

df["Day of the week"] = df["Day of the week"].str.title()

df["Traffic Situation"] = df["Traffic Situation"].str.lower()

valid_labels = ["low", "normal", "high", "heavy"]

df.loc[
    ~df["Traffic Situation"].isin(valid_labels),
    "Traffic Situation"
] = np.nan

df["Traffic Situation"] = df["Traffic Situation"].fillna(
    df["Traffic Situation"].mode()[0]
)

df = df.drop_duplicates()

df = df.drop_duplicates(
    subset=["Date", "Time"],
    keep="first"
)

outlier_columns = [
    "CarCount",
    "BikeCount",
    "BusCount",
    "TruckCount",
    "Total"
]

df["Outlier"] = False

for column in outlier_columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = (
        (df[column] < lower_limit)
        | (df[column] > upper_limit)
    )

    df.loc[outliers, "Outlier"] = True

    print(column, "Outliers:", outliers.sum())

df.to_csv("Traffic_Cleaned.csv", index=False)

print("Cleaned Dataset:", df.shape)
print("Saved as Traffic_Cleaned.csv")
print("Missing Values:")
print(df.isnull().sum())
print("Traffic Classification:")
print(df["Traffic Situation"].value_counts())
