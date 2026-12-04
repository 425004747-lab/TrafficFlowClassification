
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("Traffic_Cleaned.csv")

df["Hour"] = pd.to_datetime(
    df["Time"],
    format="%I:%M:%S %p",
    errors="coerce"
).dt.hour

df["Date"] = pd.to_numeric(df["Date"], errors="coerce")

df = df.dropna(
    subset=[
        "CarCount",
        "BikeCount",
        "BusCount",
        "TruckCount",
        "Date",
        "Hour",
        "Day of the week",
        "Traffic Situation"
    ]
)

numeric_features = [
    "CarCount",
    "BikeCount",
    "BusCount",
    "TruckCount",
    "Date",
    "Hour"
]

categorical_features = [
    "Day of the week"
]

X = df[numeric_features + categorical_features]

y = df["Traffic Situation"]

numeric_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore"
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000))
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Classification Model: Logistic Regression")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

joblib.dump(
    model,
    "traffic_classification_model.joblib"
)

preprocessor = model.named_steps["preprocessor"]

X_transformed = preprocessor.transform(X)

feature_names = preprocessor.get_feature_names_out()

encoded_scaled_df = pd.DataFrame(
    X_transformed,
    columns=feature_names
)

encoded_scaled_df["Traffic Situation"] = y.reset_index(drop=True)

encoded_scaled_df.to_csv(
    "Traffic_Encoded_Scaled.csv",
    index=False
)

print("\nModel saved as traffic_classification_model.joblib")
print("Encoded and scaled data saved as Traffic_Encoded_Scaled.csv")


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Traffic Situation",
    order=["low", "normal", "high", "heavy"]
)

plt.title("Distribution of Traffic Situations")
plt.xlabel("Traffic Situation")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("traffic_distribution.png")
plt.show()

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["low", "normal", "high", "heavy"]
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["low", "normal", "high", "heavy"],
    yticklabels=["low", "normal", "high", "heavy"]
)

plt.title("Traffic Classification Confusion Matrix")
plt.xlabel("Predicted Traffic Situation")
plt.ylabel("Actual Traffic Situation")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

results.to_csv("Traffic_Prediction_Results.csv", index=False)
