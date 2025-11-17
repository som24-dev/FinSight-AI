# src/train.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, mean_absolute_error
import joblib
from src.features import preprocess_txns, monthly_agg
import os

# Base directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "synthetic_transactions.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)  # Ensure model directory exists


def train_all(path_csv=DATA_PATH, out_dir=MODEL_DIR):

    # Load dataset
    df = pd.read_csv(path_csv, parse_dates=['timestamp'])
    df = preprocess_txns(df)

    # Monthly aggregation
    monthly = monthly_agg(df)

    # Create lag features
    monthly = monthly.sort_values(['user_id', 'year_month'])
    monthly['month_index'] = monthly.groupby('user_id').cumcount()

    for lag in range(1, 4):
        monthly[f'lag_{lag}'] = monthly.groupby('user_id')['month_spend'].shift(lag)

    monthly = monthly.dropna().reset_index(drop=True)

    # -----------------------------
    # 1) Spend Forecasting Model
    # -----------------------------
    features = [f'lag_{i}' for i in range(1, 4)] + ['txn_count']
    X = monthly[features]
    y = monthly['month_spend']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    reg = RandomForestRegressor(
        n_estimators=120, random_state=42, n_jobs=-1
    )
    reg.fit(X_train, y_train)
    preds = reg.predict(X_test)

    print("MAE (spend forecast):", mean_absolute_error(y_test, preds))
    joblib.dump(reg, os.path.join(out_dir, "spend_forecaster.joblib"))

    # -----------------------------
    # 2) Overspend Risk Classifier
    # -----------------------------
    # Get each user's median salary
    salary_df = df[df["category"] == "Salary"].groupby("user_id")["amount"].median()
    salary_df = salary_df.rename("median_salary")

    # Map salary to monthly table
    monthly['median_income'] = monthly['user_id'].map(salary_df)

    # Fallback: if salary missing, use median spending of that user
    fallback_income = df.groupby("user_id")["amount"].median()
    monthly['median_income'] = monthly['median_income'].fillna(
        monthly['user_id'].map(fallback_income)
    )

    # Now create risk label
    monthly['risk_label'] = (
        monthly['month_spend'] > 0.6 * monthly['median_income']
    ).astype(int)

    Xr = monthly[features].fillna(0)
    yr = monthly['risk_label']

    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        Xr, yr, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=120, random_state=42, n_jobs=-1
    )
    clf.fit(Xr_train, yr_train)

    print("\nRisk Classifier Report:\n")
    print(classification_report(yr_test, clf.predict(Xr_test)))

    joblib.dump(clf, os.path.join(out_dir, "risk_classifier.joblib"))

    # -----------------------------
    # 3) Transaction Category Classifier
    # -----------------------------
    df_cat = df.copy()
    df_cat["merchant_hash"] = df_cat["merchant"].astype("category").cat.codes

    cat_features = ["amount", "hour", "merchant_hash"]
    Xc = df_cat[cat_features]
    yc = df_cat["category"]

    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        Xc, yc, test_size=0.2, random_state=42
    )

    clf_cat = RandomForestClassifier(
        n_estimators=80, random_state=42, n_jobs=-1
    )
    clf_cat.fit(Xc_train, yc_train)

    print("\nTransaction Categorizer Report:\n")
    print(classification_report(yc_test, clf_cat.predict(Xc_test)))

    joblib.dump(clf_cat, os.path.join(out_dir, "txn_cat_model.joblib"))


# Run script
if __name__ == "__main__":
    train_all()
