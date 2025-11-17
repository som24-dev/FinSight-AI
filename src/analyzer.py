import pandas as pd
import numpy as np
import joblib
from datetime import datetime

# =====================================================================
#  LOAD MERCHANT LABEL CSV (YOUR MANUAL CATEGORY DATASET)
# =====================================================================

merchant_map = pd.read_csv("merchant_labels.csv")
merchant_map["merchant_clean"] = merchant_map["merchant"].str.lower().str.strip()
merchant_dict = dict(zip(merchant_map["merchant_clean"], merchant_map["category"]))


# =====================================================================
#  TEXT CLEANING HELPERS
# =====================================================================

import re

def split_camel_or_caps(name: str) -> str:
    if not name:
        return name

    # Add spaces between lower→Upper
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)

    # Add spaces between ALLCAPS + lowercase
    name = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", name)

    # Add space between letters and digits
    name = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", name)

    # Expand fully merged uppercase names
    if name.isupper():
        name = " ".join(re.findall(r"[A-Z]+", name))

    # Remove extra spaces
    name = " ".join(name.split())
    return name


def clean_merchant_name(raw: str) -> str:
    """
    Cleans merchant name:
      ✔ Fixes merged names
      ✔ Removes bank references
      ✔ Removes UPI junk
      ✔ Normalizes to lowercase
      ✔ Returns key to check in merchant_dict
    """
    if not raw:
        return "unknown_merchant"

    name = raw.strip()

    # Remove bank names
    name = re.sub(r"(State Bank of India|HDFC|ICICI|Axis|SBI)\s*\d*", "", name, flags=re.I)

    # Remove UPI transaction parts
    name = re.sub(r"UPI Transaction ID[:\s]*\d+", "", name, flags=re.I)

    # Fix merged patterns
    name = split_camel_or_caps(name)

    # Normalize spaces + lowercase
    name = " ".join(name.split()).lower().strip()

    # Direct CSV match → merchant_dict
    if name in merchant_dict:
        return name

    return name


# =====================================================================
#  ML CATEGORY MODEL + RULES
# =====================================================================

from src.helpers.categorizer_rules import rule_based_category
from src.helpers.insights_engine import generate_insights

# Load your ML model
category_model = joblib.load("models/category_classifier.joblib")


def hybrid_category(merchant, amount=0):
    """
    CATEGORY PRIORITY:
      1️⃣ Merchant CSV (your custom dataset)
      2️⃣ ML classifier (>=60% confidence)
      3️⃣ Rule-based fallback
      4️⃣ 'Others'
    """
    merchant_clean = clean_merchant_name(merchant)

    # 1. CSV LOOKUP
    if merchant_clean in merchant_dict:
        return merchant_dict[merchant_clean]

    # 2. ML MODEL
    try:
        probs = category_model.predict_proba([merchant_clean])[0]
        max_prob = max(probs)
        pred = category_model.classes_[np.argmax(probs)]

        if max_prob >= 0.60:
            return pred
    except:
        pass

    # 3. Rules fallback
    rule_cat = rule_based_category(merchant_clean, amount)
    if rule_cat != "Others":
        return rule_cat

    # 4. Final fallback
    return "Others"


# =====================================================================
#  SUMMARY GENERATION
# =====================================================================

def compute_summary(df: pd.DataFrame):
    summary = {}

    total_spend = df[df["type"] == "debit"]["amount"].sum()
    total_income = df[df["type"] == "credit"]["amount"].sum()
    net = total_income - total_spend

    summary["Total Income"] = f"₹{total_income:,.2f}"
    summary["Total Spent"] = f"₹{total_spend:,.2f}"
    summary["Net Balance"] = f"₹{net:,.2f}"

    summary["Start Date"] = str(df["date"].min())
    summary["End Date"] = str(df["date"].max())

    date_range = (df["date"].max() - df["date"].min()).days + 1
    summary["Average Daily Spend"] = f"₹{(total_spend / date_range):.2f}"

    # Top category
    spend_only = df[df["type"] == "debit"]
    cat_spend = spend_only.groupby("category")["amount"].sum().sort_values(ascending=False)

    if len(cat_spend) > 0:
        summary["Top Category"] = cat_spend.index[0]
        summary["Top Category Spend"] = f"₹{cat_spend.iloc[0]:,.2f}"

    return summary


# =====================================================================
#  MONTHLY AGGREGATION
# =====================================================================

def compute_monthly_stats(df: pd.DataFrame):
    df["year_month"] = df["date"].dt.to_period("M").astype(str)

    monthly = df.groupby(["year_month", "type"])["amount"].sum().unstack().fillna(0)
    monthly.columns = ["credit", "debit"]
    monthly["net"] = monthly["credit"] - monthly["debit"]

    return monthly.reset_index()


# =====================================================================
#  BASIC RULE INSIGHTS
# =====================================================================

def basic_insights(df: pd.DataFrame):
    insights = []

    total_spend = df[df["type"] == "debit"]["amount"].sum()
    food_spend = df[df["category"] == "Food"]["amount"].sum()
    travel_spend = df[df["category"] == "Travel"]["amount"].sum()

    if food_spend > 0.25 * total_spend:
        insights.append("You spend heavily on Food — consider reducing outside eating.")

    if travel_spend > 0.20 * total_spend:
        insights.append("Travel/Fuel expenses form a large part of your spending.")

    if len(df[df["amount"] > 1000]) > 0:
        insights.append("You made multiple transactions above ₹1000 — try to spread out large spends.")

    if len(df[df["category"] == "Rewards"]) > 0:
        rcount = len(df[df["category"] == "Rewards"])
        insights.append(f"You received {rcount} rewards/cashbacks.")

    return insights


# =====================================================================
#  RISK & FORECAST PLACEHOLDER
# =====================================================================

def generate_risk_and_forecast(df):
    """
    Placeholder risk model.
    ML model can be plugged here later.
    """
    last_month_spend = df[df["type"] == "debit"]["amount"].sum()
    forecast = last_month_spend * 1.08
    risk_flag = 1 if last_month_spend > forecast * 0.8 else 0

    return {
        "risk_label": risk_flag,
        "forecast_amount": float(forecast),
        "risk_prob": 0.7 if risk_flag else 0.2,
    }


# =====================================================================
#  MAIN ANALYZER (USED BY app.py)
# =====================================================================

def analyze_transactions(df: pd.DataFrame, user_id=1):
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # CATEGORY DETECTION (CSV → ML → Rules)
    df["category"] = df.apply(
        lambda r: hybrid_category(r["merchant"], r["amount"]),
        axis=1
    )

    monthly = compute_monthly_stats(df)
    summary = compute_summary(df)

    basic = basic_insights(df)
    smart = generate_insights(df)

    insights_combined = basic + smart

    risk = generate_risk_and_forecast(df)

    return {
        "transactions": df,
        "monthly": monthly,
        "summary": summary,
        "insights": insights_combined,
        "risk": risk,
    }
