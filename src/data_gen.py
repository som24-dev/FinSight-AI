# src/data_gen.py
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def random_date(start, end):
    return start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))

def generate_transactions(n_users=500, months=12, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    categories = ['Food', 'Bills', 'Travel', 'Rent', 'Shopping', 'Entertainment', 'Healthcare', 'Salary', 'Transfer']
    merchants = {
        'Food': ['McD', 'CafeBrew', 'HomeCook'],
        'Bills': ['ElectricCo', 'WaterCorp', 'InternetInc'],
        'Travel': ['Uber', 'MetroRail', 'AirlineX'],
        'Rent': ['Landlord'],
        'Shopping': ['MallShop', 'OnlineStore'],
        'Entertainment': ['Netflix', 'Cinema'],
        'Healthcare': ['Pharmacy', 'Clinic'],
        'Salary': ['Employer'],
        'Transfer': ['BankTransfer']
    }
    rows = []
    today = datetime.now()
    start = today - timedelta(days=30*months)
    user_profiles = {}

    # create user-level baseline (income, spending pattern)
    for uid in range(1, n_users+1):
        monthly_income = int(np.random.normal(45000, 20000))
        risk_profile = np.random.choice(['low','medium','high'], p=[0.5,0.35,0.15])
        user_profiles[uid] = {'income': max(8000, monthly_income), 'risk': risk_profile}

    for uid in range(1, n_users+1):
        income = user_profiles[uid]['income']
        # number of transactions per month
        avg_txn_per_month = int(np.clip(np.random.normal(45, 20), 10, 120))
        total_txn = avg_txn_per_month * months
        for _ in range(total_txn):
            dt = random_date(start, today)
            # make some salary/transfer monthly
            if np.random.rand() < 0.02:
                cat = 'Salary'
                amt = income
            else:
                cat = np.random.choice(categories[:-2], p=[0.25,0.15,0.12,0.1,0.18,0.1,0.1])
                merchant = np.random.choice(merchants.get(cat, ['Unknown']))
                # amount distribution by category
                base = {
                    'Food': (50, 300),
                    'Bills': (200, 5000),
                    'Travel': (20, 5000),
                    'Rent': (5000, 40000),
                    'Shopping': (100, 20000),
                    'Entertainment': (50, 2000),
                    'Healthcare': (50, 5000)
                }.get(cat, (10,1000))
                amt = round(max(5, np.random.gamma(2, base[0]/2)), 2)
            rows.append({
                'user_id': uid,
                'timestamp': dt,
                'amount': round(amt,2),
                'merchant': merchant if cat!='Salary' else 'Employer',
                'category': cat  # we include category as label (for supervised training)
            })

    df = pd.DataFrame(rows)
    df = df.sort_values(['user_id','timestamp']).reset_index(drop=True)
    # Add derived columns
    df['date'] = df['timestamp'].dt.date
    df['year_month'] = df['timestamp'].dt.to_period('M').astype(str)
    return df

if __name__ == "__main__":
    df = generate_transactions(n_users=300, months=12)
    df.to_csv(r"F:\ai-financial-guardian\data\synthetic_transactions.csv", index=False)
    print("Saved dataset with", len(df), "rows to data/synthetic_transactions.csv")
