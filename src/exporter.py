import json
import pandas as pd

from src.helpers.pdf_report_builder import build_pdf_report


# ---------------------------------------------------------
# CSV Export
# ---------------------------------------------------------

def export_csv(df: pd.DataFrame, out_path="transactions.csv"):
    df.to_csv(out_path, index=False)
    return out_path



# ---------------------------------------------------------
# JSON Export
# ---------------------------------------------------------

def export_json(results: dict, out_path="report.json"):
    """
    Export dictionary results into a clean JSON.
    Handles DataFrame → dict conversion.
    Ensures timestamps are converted to strings.
    """

    df_clean = results["transactions"].copy()
    df_clean["timestamp"] = df_clean["timestamp"].astype(str)
    df_clean["date"] = df_clean["date"].astype(str)

    json_ready = {
        "summary": {k: str(v) for k, v in results["summary"].items()},
        "insights": results["insights"],
        "risk": results["risk"],
        "monthly": results["monthly"].to_dict(orient="records"),
        "transactions": df_clean.to_dict(orient="records"),
    }

    with open(out_path, "w") as f:
        json.dump(json_ready, f, indent=4)

    return out_path



# ---------------------------------------------------------
# Professional PDF Export (Upgrade 5)
# ---------------------------------------------------------

def export_pdf_report(summary, transactions_df, insights, out_path="financial_report.pdf"):
    """
    Wrapper around the advanced multi-page report builder.
    Ensures data is safe for PDF generation.
    """

    df_clean = transactions_df.copy()

    # Ensure timestamp and date are strings
    if "timestamp" in df_clean.columns:
        df_clean["timestamp"] = df_clean["timestamp"].astype(str)
    if "date" in df_clean.columns:
        df_clean["date"] = df_clean["date"].astype(str)

    # Ensure summary values are strings
    summary_clean = {k: str(v) for k, v in summary.items()}

    path = build_pdf_report(
        summary=summary_clean,
        transactions=df_clean,
        insights=insights,
        out_path=out_path
    )

    return path
