import pandas as pd
import numpy as np
import random
import calendar
from datetime import datetime, timedelta

def generate_user_transactions(user_id, start_months=6, seed=None):
    if seed:
        random.seed(seed)
        np.random.seed(seed)

    categories = {
        "Food": (150, 800),
        "Shopping": (300, 2000),
        "Bills": (200, 1200),
        "Entertainment": (100, 800),
        "Travel": (400, 3000),
        "Groceries": (200, 1200)
    }

    merchants = {
        "Food": ["Zomato", "Swiggy", "Starbucks", "Local Cafe"],
        "Shopping": ["Amazon", "Flipkart", "Myntra", "Ajio"],
        "Bills": ["Electricity Board", "Water Supply", "Internet Provider"],
        "Entertainment": ["PVR Cinemas", "BookMyShow", "Spotify"],
        "Travel": ["Uber", "Ola", "IRCTC", "MakeMyTrip"],
        "Groceries": ["DMart", "Reliance Fresh", "BigBazaar"]
    }

    # Random income for each user
    monthly_salary = random.randint(30000, 80000)

    # Decide if user is high-risk (50/50 balanced)
    risk_flag = random.choice([0, 1])

    # Generate months
    today = pd.Timestamp.today()
    months = [(today - pd.DateOffset(months=i)).to_period('M') for i in range(start_months)]
    months = sorted(months)  # old → new

    rows = []

    for ym in months:
        year = ym.year
        month = ym.month
        days_in_month = calendar.monthrange(year, month)[1]

        # Income transaction
        rows.append({
            "timestamp": pd.Timestamp(year=year, month=month, day=1, hour=10),
            "merchant": "Salary",
            "amount": monthly_salary,
            "upi_id": None,
            "type": "credit",
            "category": "Salary",
            "user_id": user_id
        })

        # Random spending pattern
        base_spend = monthly_salary * (0.45 if risk_flag == 0 else 0.75)
        num_tx = random.randint(30, 55)

        for _ in range(num_tx):
            cat = random.choice(list(categories.keys()))
            low, high = categories[cat]
            amt = random.randint(low, high)
            merch = random.choice(merchants[cat])
            day = random.randint(1, days_in_month)
            hour = random.randint(8, 22)

            rows.append({
                "timestamp": pd.Timestamp(year=year, month=month, day=day, hour=hour),
                "merchant": merch,
                "amount": amt,
                "upi_id": f"user{user_id}@upi",
                "type": "debit",
                "category": cat,
                "user_id": user_id
            })

    df = pd.DataFrame(rows)
    df["year_month"] = df["timestamp"].dt.to_period("M")

    return df, risk_flag


def generate_dataset(n_users=20, months=6, seed=42):
    all_data = []
    labels = {}

    for uid in range(1, n_users + 1):
        df_user, risk = generate_user_transactions(uid, months, seed+uid)
        all_data.append(df_user)
        labels[uid] = risk

    df = pd.concat(all_data, ignore_index=True)
    return df, labels


if __name__ == "__main__":
    df, labels = generate_dataset()
    df.to_csv("risk_training_data.csv", index=False)
    print("CSV saved as risk_training_data.csv")
    print("Risk labels per user:", labels)
