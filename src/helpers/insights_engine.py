import pandas as pd
from collections import Counter

def generate_insights(df: pd.DataFrame):
    insights = []

    # Top merchant
    top_merchant = df.groupby("merchant")["amount"].sum().sort_values(ascending=False)
    if not top_merchant.empty:
        m = top_merchant.index[0]
        amt = top_merchant.iloc[0]
        insights.append(f"Your highest spend merchant is {m} with ₹{amt:.2f}.")

    # Top category
    top_cat = df.groupby("category")["amount"].sum().sort_values(ascending=False)
    if not top_cat.empty:
        c = top_cat.index[0]
        cat_amt = top_cat.iloc[0]
        insights.append(f"Your highest category is {c} with ₹{cat_amt:.2f} spent.")

    # Times of day
    hour_groups = df.groupby(df['timestamp'].dt.hour)['amount'].sum()
    if not hour_groups.empty:
        peak_hour = hour_groups.idxmax()
        insights.append(f"You spend most during {peak_hour}:00 hours.")

    # Recurring merchants
    recurring = [m for m, count in Counter(df["merchant"]).items() if count >= 3]
    if recurring:
        insights.append(f"Recurring merchants: {', '.join(recurring[:5])}")

    # Large spends
    large = df[df["amount"] > 1000]
    if not large.empty:
        insights.append("You made multiple large-value transactions above ₹1000.")

    return insights
