import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
import joblib

# Load dataset
df = pd.read_csv("risk_training_data.csv", parse_dates=["timestamp"])
df["year_month"] = df["timestamp"].dt.to_period("M")

# Aggregate monthly data
monthly = df.groupby(["user_id", "year_month"]).agg(
    month_spend=("amount", lambda x: x[df.loc[x.index, "type"] == "debit"].sum()),
    month_income=("amount", lambda x: x[df.loc[x.index, "type"] == "credit"].sum()),
).reset_index()

# Sort for lag creation
monthly = monthly.sort_values(["user_id", "year_month"])

# Create lag features
for lag in [1, 2, 3]:
    monthly[f"lag_{lag}"] = monthly.groupby("user_id")["month_spend"].shift(lag)

monthly = monthly.dropna()

# Prepare training data
X = monthly[["month_spend", "lag_1", "lag_2", "lag_3"]]
y = monthly["month_spend"]  # Predict next month spend

# Train model
model = GradientBoostingRegressor()
model.fit(X, y)

# Save model
joblib.dump(model, "models/spend_model.pkl")
print("Spend model saved to models/spend_model.pkl")
