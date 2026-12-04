import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

raw = pd.read_csv("Traffic.csv")
cleaned = pd.read_csv("Traffic_Cleaned.csv")
encoded = pd.read_csv("Traffic_Encoded_Scaled.csv")

# cleaned: 
for c in ["CarCount", "BikeCount", "BusCount", "TruckCount", "Total"]:
    cleaned[c] = cleaned[c].astype(int)

# encoded: 
encoded.columns = [c.replace("num__", "").replace("cat__Day of the week_", "Day_") for c in encoded.columns]
day_cols = [c for c in encoded.columns if c.startswith("Day_")]
encoded[day_cols] = encoded[day_cols].astype(int)
encoded = encoded.round(2)

def show(title, df):
    print("=" * 60)
    print(title)
    print("Rows:", df.shape[0], "| Columns:", df.shape[1])
    print("=" * 60)
    print(df.head().to_string(index=False))
    print()

show("BEFORE: Traffic.csv", raw)
show("AFTER CLEANING: Traffic_Cleaned.csv", cleaned)
show("AFTER ENCODING AND SCALING: Traffic_Encoded_Scaled.csv", encoded)