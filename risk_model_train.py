import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# ------------------- Load dataset -------------------
df = pd.read_csv("risk_training_data.csv", parse_dates=["timestamp"])
df["year_month"] = df["timestamp"].dt.to_period("M")

# ------------------- Feature Engineering -------------------

# Aggregate per user, per month
monthly = df.groupby(["user_id", "year_month"]).agg(
    month_spend=("amount", lambda x: x[df.loc[x.index, "type"] == "debit"].sum()),
    month_income=("amount", lambda x: x[df.loc[x.index, "type"] == "credit"].sum()),
).reset_index()

# Extract risk labels (per user)
labels_df = monthly.groupby("user_id")["month_spend"].sum().reset_index()
labels_df["risk_label"] = labels_df["month_spend"].rank(pct=True)  # high spenders = high risk
labels_df["risk_label"] = (labels_df["risk_label"] > 0.5).astype(int)

# Merge labels
monthly = monthly.merge(labels_df[["user_id", "risk_label"]], on="user_id", how="left")

# Create lag features
monthly = monthly.sort_values(["user_id", "year_month"])

for lag in [1, 2, 3]:
    monthly[f"lag_{lag}"] = monthly.groupby("user_id")["month_spend"].shift(lag)

monthly = monthly.dropna()

# Create trend features
monthly["growth_1"] = (monthly["month_spend"] - monthly["lag_1"]) / monthly["lag_1"]
monthly["growth_2"] = (monthly["lag_1"] - monthly["lag_2"]) / monthly["lag_2"]
monthly["volatility"] = monthly[["lag_1", "lag_2", "lag_3"]].std(axis=1)

# ------------------- Prepare training data -------------------
features = [
    "month_spend", "month_income", "lag_1", "lag_2", "lag_3",
    "growth_1", "growth_2", "volatility"
]

X = monthly[features]
y = monthly["risk_label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------- Train Model -------------------
model = GradientBoostingClassifier()
model.fit(X_train, y_train)

# ------------------- Evaluation -------------------
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ------------------- Save Model -------------------
joblib.dump(model, "models/risk_model.pkl")
print("\nModel saved to models/risk_model.pkl")
