import joblib
import numpy as np

def load_models(path="models"):
    models = {
        "spend": joblib.load(f"{path}/spend_model.pkl"),
        "risk": joblib.load(f"{path}/risk_model.pkl")
    }
    return models


def predict_next_month_spend(model, df):
    """Use the latest row to predict next-month spending."""
    features = ["month_spend", "lag_1", "lag_2", "lag_3"]
    latest = df.iloc[-1:][features]
    pred = model.predict(latest)[0]
    return float(pred)


def predict_risk(model, df):
    """
    df = monthly aggregated dataframe with lag columns already present.
    """

    features = [
        "month_spend", "month_income",
        "lag_1", "lag_2", "lag_3",
        "growth_1", "growth_2", "volatility"
    ]

    latest = df.iloc[-1:][features]

    prob = model.predict_proba(latest)[0][1]
    label = 1 if prob > 0.55 else 0  # Balanced threshold

    return {
        "risk_label": label,
        "risk_prob": float(prob)
    }
