# src/features.py
import pandas as pd
import numpy as np

def preprocess_txns(df):
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['weekday'] = df['timestamp'].dt.weekday
    # amount log
    df['amount_log'] = np.log1p(df['amount'])
    return df

def monthly_agg(df):
    # monthly total spending per user (exclude Salary)
    df_spend = df[df['category']!='Salary'].groupby(['user_id','year_month']).agg(
        month_spend=('amount','sum'),
        txn_count=('amount','count')
    ).reset_index()
    return df_spend
