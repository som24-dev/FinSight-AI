import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import calendar
import random
from datetime import datetime, timedelta

# --- NEW MODULES FOR PDF ANALYSIS ---
from src.pdf_extractor import extract_transactions_from_pdf
from src.analyzer import analyze_transactions
from src.exporter import export_csv, export_json, export_pdf_report

# --- EXISTING ML PIPELINE MODULES ---
from src.features import preprocess_txns, monthly_agg
from src.inference import load_models, predict_next_month_spend, predict_risk

st.set_page_config(page_title="AI Financial Guardian", layout="wide")

st.title("FinSight AI – Your Intelligent Personal Finance Advisor")

# ---------------------- Helper: C2 synthetic month generator ----------------------
def generate_synthetic_months_for_user(df_user, min_months=3, seed=None):
    """
    If df_user contains fewer than min_months unique year_months,
    generate realistic synthetic past months until there are min_months months.
    Returns augmented df_user and list of added months (as Period strings).
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # ensure timestamp is datetime
    if df_user['timestamp'].dtype == 'O' or not np.issubdtype(df_user['timestamp'].dtype, np.datetime64):
        df_user['timestamp'] = pd.to_datetime(df_user['timestamp'])

    # ensure required columns exist
    if 'category' not in df_user.columns:
        df_user['category'] = 'Misc'
    if 'merchant' not in df_user.columns:
        df_user['merchant'] = 'Unknown'
    if 'amount' not in df_user.columns:
        df_user['amount'] = 0
    if 'upi_id' not in df_user.columns:
        df_user['upi_id'] = None
    if 'type' not in df_user.columns:
        df_user['type'] = 'debit'
    if 'user_id' not in df_user.columns:
        df_user['user_id'] = 1

    df_user['year_month'] = df_user['timestamp'].dt.to_period('M')
    existing_periods = sorted(df_user['year_month'].unique())
    added_periods = []

    if len(existing_periods) >= min_months:
        return df_user, added_periods

    earliest = existing_periods[0]
    if not isinstance(earliest, pd.Period):
        earliest = pd.Period(str(earliest), freq='M')

    needed = min_months - len(existing_periods)
    synth_rows = []

    cat_counts = df_user['category'].value_counts(normalize=True).to_dict()
    merchants = df_user['merchant'].value_counts(normalize=True).to_dict()
    overall_amounts = df_user['amount'].values
    
    cat_amounts = {}
    for cat in df_user['category'].unique():
        vals = df_user.loc[df_user['category'] == cat, 'amount'].values
        if len(vals) > 0:
            cat_amounts[cat] = vals

    most_common_upi = df_user['upi_id'].mode().iloc[0] if (not df_user['upi_id'].mode().empty) else None
    most_common_type = df_user['type'].mode().iloc[0] if (not df_user['type'].mode().empty) else 'debit'
    user_id_val = df_user['user_id'].iloc[0]

    current_anchor = earliest

    for i in range(1, needed + 1):
        synth_period = current_anchor - i
        added_periods.append(str(synth_period))

        base_n = max(int(len(df_user) * 0.6 / max(1, len(existing_periods))), 3)
        n_tx = int(max(3, base_n * random.uniform(0.7, 1.3)))

        year = synth_period.year
        month = synth_period.month
        month_days = calendar.monthrange(year, month)[1]

        for _ in range(n_tx):

            if len(cat_counts) > 0:
                cats, probs = zip(*cat_counts.items())
                category = np.random.choice(cats, p=list(probs))
            else:
                category = random.choice(list(cat_amounts.keys())) if cat_amounts else "Misc"

            if len(merchants) > 0 and random.random() < 0.9:
                mers, mprobs = zip(*merchants.items())
                merchant = np.random.choice(mers, p=list(mprobs))
            else:
                merchant = f"{category}_Store_{random.randint(1,999)}"

            if category in cat_amounts and len(cat_amounts[category]) > 0:
                sample_base = float(np.random.choice(cat_amounts[category]))
            elif len(overall_amounts) > 0:
                sample_base = float(np.random.choice(overall_amounts))
            else:
                sample_base = float(random.uniform(50, 500))

            amount = round(sample_base * random.uniform(0.85, 1.15))
            if amount <= 0:
                amount = max(10, int(abs(amount)))

            day = random.randint(1, month_days)
            hour = random.randint(7, 22)
            minute = random.randint(0, 59)
            second = random.randint(0, 59)

            ts = pd.Timestamp(year=year, month=month, day=day, hour=hour, minute=minute, second=second)

            upi_chance = 0.9
            upi_id = most_common_upi if (most_common_upi is not None and random.random() < upi_chance) else None

            tx_type = most_common_type if random.random() < 0.95 else 'debit'

            synth_rows.append({
                'timestamp': ts,
                'merchant': merchant,
                'amount': amount,
                'upi_id': upi_id,
                'type': tx_type,
                'category': category,
                'user_id': user_id_val
            })

    if len(synth_rows) > 0:
        synth_df = pd.DataFrame(synth_rows)
        synth_df['year_month'] = synth_df['timestamp'].dt.to_period('M')
        df_user = pd.concat([df_user, synth_df], ignore_index=True, sort=False)
        df_user['year_month'] = df_user['timestamp'].dt.to_period('M')

    return df_user, added_periods


def ensure_min_months_all_users(df, min_months=3):
    added_summary = {}
    out_frames = []

    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    else:
        df['timestamp'] = pd.Timestamp.now()

    for col, default in [('category', 'Misc'), ('merchant', 'Unknown'),
                         ('amount', 0), ('upi_id', None), ('type', 'debit')]:
        if col not in df.columns:
            df[col] = default

    if 'user_id' not in df.columns:
        df['user_id'] = 1

    for uid in sorted(df['user_id'].unique()):
        df_user = df[df['user_id'] == uid].copy()
        df_user['timestamp'] = pd.to_datetime(df_user['timestamp'])
        df_user['year_month'] = df_user['timestamp'].dt.to_period('M')

        df_user_aug, added = generate_synthetic_months_for_user(df_user, min_months=min_months)
        added_summary[uid] = added
        out_frames.append(df_user_aug)

    df_out = pd.concat(out_frames, ignore_index=True, sort=False)
    df_out['timestamp'] = pd.to_datetime(df_out['timestamp'])
    df_out['year_month'] = df_out['timestamp'].dt.to_period('M')
    return df_out, added_summary


# ======================================================================
#                           MAIN APP
# ======================================================================

st.sidebar.header("Choose Mode")
main_mode = st.sidebar.selectbox(
    "Select an operation:",
    ["Upload PDF (Real User Mode)", "ML Demo Mode (Synthetic / CSV)"]
)

# ======================================================================
#                   SECTION 1 – REAL USER PDF MODE
# ======================================================================

if main_mode == "Upload PDF (Real User Mode)":

    st.header("📄 Upload Your Transaction PDF (GPay / PhonePe / Paytm / Bank)")

    uploaded_pdf = st.file_uploader("Upload Transaction PDF", type=["pdf"])

    if uploaded_pdf:
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_pdf.read())

        st.success("PDF uploaded successfully. Extracting transactions...")

        try:
            pdf_df = extract_transactions_from_pdf("temp.pdf")

            if pdf_df.empty:
                st.error("No transactions were detected in this PDF. Try another file.")
            else:
                pdf_df['timestamp'] = pd.to_datetime(pdf_df['timestamp'])
                if 'user_id' not in pdf_df.columns:
                    pdf_df['user_id'] = 1

                if 'type' not in pdf_df.columns:
                    pdf_df['type'] = 'debit'
                if 'upi_id' not in pdf_df.columns:
                    pdf_df['upi_id'] = None
                if 'merchant' not in pdf_df.columns:
                    pdf_df['merchant'] = 'Unknown'
                if 'category' not in pdf_df.columns:
                    pdf_df['category'] = 'Misc'

                pdf_df['year_month'] = pdf_df['timestamp'].dt.to_period('M')

                st.subheader("Extracted Transactions")
                st.write("Total transactions extracted:", pdf_df.shape[0])
                st.dataframe(pdf_df, use_container_width=True, height=600)

                st.info("Running AI-powered financial analysis...")

                results = analyze_transactions(pdf_df, user_id=1)

                st.subheader("📌 Monthly Summary")
                st.json(results["summary"])

                st.subheader("📌 AI Insights & Recommendations")
                for ins in results["insights"]:
                    st.write("•", ins)

                st.subheader("📌 Overspend Risk & Forecast")
                st.write("Risk Level:", "🔴 HIGH" if results["risk"]["risk_label"] == 1 else "🟢 LOW")
                st.write("Risk Probability:", results["risk"].get("risk_prob"))
                st.write("Predicted Next Month Spend:", results["risk"].get("forecast_amount"))

                st.subheader("📌 Category Breakdown")
                spend_df = results["transactions"][results["transactions"]["type"] == "debit"]
                st.bar_chart(spend_df.groupby("category")["amount"].sum())

                st.subheader("⬇ Export Your Reports")

                csv_path = export_csv(results["transactions"], out_path="transactions.csv")
                st.download_button(
                    "Download CSV",
                    data=open(csv_path, "rb"),
                    file_name="transactions.csv",
                    mime="text/csv"
                )

                json_path = export_json(results, out_path="report.json")
                st.download_button(
                    "Download JSON",
                    data=open(json_path, "rb"),
                    file_name="report.json",
                    mime="application/json"
                )

                pdf_path = export_pdf_report(
                    summary=results["summary"],
                    transactions_df=results["transactions"],
                    insights=results["insights"],
                    out_path="AI_Financial_Report.pdf"
                )

                st.download_button(
                    "Download Professional PDF Report",
                    data=open(pdf_path, "rb"),
                    file_name="AI_Financial_Report.pdf",
                    mime="application/pdf"
                )

        except Exception as e:
            st.error(f"Error processing PDF: {str(e)}")

# ========================= END PART 1/5 =========================
# ======================================================================
#                   SECTION 2 – ML DEMO MODE (SYNTHETIC / CSV)
# ======================================================================

if main_mode == "ML Demo Mode (Synthetic / CSV)":

    st.header("📊 ML Demo Mode (Synthetic Dataset / CSV)")

    # Sidebar Controls
    st.sidebar.header("Load Data / Models")
    data_choice = st.sidebar.radio("Load data", ("Generate synthetic", "Upload CSV"))

    # -------------------- Generate Synthetic --------------------
    if data_choice == "Generate synthetic":
        st.sidebar.write("Generate a synthetic dataset of multiple months.")
        if st.sidebar.button("Generate sample dataset (5k rows)"):

            from src.data_gen import generate_transactions
            df = generate_transactions(n_users=200, months=9)

            # ensure timestamp and year_month
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                df["year_month"] = df["timestamp"].dt.to_period("M")

            # ensure required columns exist
            if "type" not in df.columns:
                df["type"] = "debit"
            if "upi_id" not in df.columns:
                df["upi_id"] = None
            if "merchant" not in df.columns:
                df["merchant"] = "Unknown"
            if "category" not in df.columns:
                df["category"] = "Misc"

            st.session_state["df"] = df
            st.success("Sample dataset generated!")

    # -------------------- Upload CSV --------------------
    elif data_choice == "Upload CSV":
        uploaded = st.sidebar.file_uploader("Upload transactions CSV", type=["csv"])

        if uploaded:
            df = pd.read_csv(uploaded, parse_dates=["timestamp"])

            # Ensure required columns
            if "user_id" not in df.columns:
                df["user_id"] = 1
            if "type" not in df.columns:
                df["type"] = "debit"
            if "upi_id" not in df.columns:
                df["upi_id"] = None
            if "merchant" not in df.columns:
                df["merchant"] = "Unknown"
            if "category" not in df.columns:
                df["category"] = "Misc"

            df["timestamp"] = pd.to_datetime(df["timestamp"])

            if "year_month" not in df.columns:
                df["year_month"] = df["timestamp"].dt.to_period("M")

            # Ensure minimum months (synthetic fill)
            df_aug, added_summary = ensure_min_months_all_users(df, min_months=3)
            st.session_state["df"] = df_aug

            # Inform user about synthetic months
            added_text = []
            for uid, months in added_summary.items():
                if months:
                    added_text.append(f"user {uid}: added months {', '.join(months)}")

            if added_text:
                st.info("Synthetic history added:\n" + "\n".join(added_text))

            st.success("CSV loaded successfully!")

    # ----------------------------------------------------------------------
    # If no data loaded yet
    # ----------------------------------------------------------------------
    if "df" not in st.session_state:
        st.info("Generate synthetic dataset or upload CSV to continue with ML demo mode.")
        st.stop()

    df = st.session_state["df"]
    df = preprocess_txns(df)

    st.subheader("Raw transactions (sample)")
    st.dataframe(df.head(200))

    # Monthly Aggregation
    monthly = monthly_agg(df)

    st.subheader("Monthly spend distribution (sample 50 users)")
    sample_users = monthly["user_id"].unique()[:50]
    chart_df = monthly[monthly["user_id"].isin(sample_users)]

    chart = alt.Chart(chart_df).mark_bar().encode(
        x="year_month:T",
        y="month_spend:Q",
        color="user_id:N",
        tooltip=["user_id", "month_spend"]
    ).properties(width=900, height=350)

    st.altair_chart(chart, use_container_width=True)

    # Load ML models
    models = load_models(path="models")

    st.sidebar.header("Select user for ML analysis")
    user_list = sorted(df["user_id"].unique())
    user = st.sidebar.selectbox("User ID", user_list)

    # User-specific data
    user_txns = df[df["user_id"] == user].copy()
    user_monthly = monthly[monthly["user_id"] == user].sort_values("year_month").copy()

    st.subheader(f"User {user} — Monthly Summary (ML Demo)")
    st.write(user_monthly.tail(6))

    # Category-wise breakdown (last 3 months)
    st.subheader("Category-wise Spending (Last 3 Months)")
    if not user_txns.empty:
        recent_txns = user_txns[user_txns["timestamp"] >= user_txns["timestamp"].max() - pd.Timedelta(days=90)]
        cat_df = recent_txns.groupby("category")["amount"].sum().reset_index()
        st.bar_chart(cat_df.set_index("category"))

    # SAFETY: Ensure type column exists
    if "type" not in user_txns.columns:
        user_txns["type"] = "debit"
    if "year_month" not in user_txns.columns:
        user_txns["year_month"] = user_txns["timestamp"].dt.to_period("M")

    # ------------------- FEATURE ENGINEERING -------------------

    user_monthly = user_monthly.reset_index(drop=True)

    # Lag features
    for lag in range(1, 4):
        user_monthly[f"lag_{lag}"] = user_monthly["month_spend"].shift(lag)

    # Compute month_income (safe)
    credits = user_txns[user_txns["type"] == "credit"].copy()
    credits["year_month"] = credits["timestamp"].dt.to_period("M")
    monthly_income = credits.groupby("year_month")["amount"].sum().to_dict()

    user_monthly["month_income"] = user_monthly["year_month"].map(monthly_income).fillna(0)

    # Growth features
    user_monthly["growth_1"] = (user_monthly["month_spend"] - user_monthly["lag_1"]) / user_monthly["lag_1"]
    user_monthly["growth_2"] = (user_monthly["lag_1"] - user_monthly["lag_2"]) / user_monthly["lag_2"]

    # Volatility
    user_monthly["volatility"] = user_monthly[["lag_1", "lag_2", "lag_3"]].std(axis=1)

    # Remove incomplete rows
    user_monthly = user_monthly.dropna()

# ========================= END PART 2/5 =========================
    # ==================== FORECAST + RISK PREDICTION ====================

    pred_spend = None
    risk_flag = None
    risk_prob = None
    suggested_budget = None

    if len(user_monthly) < 1:
        st.warning("Not enough historical months for forecasting (need 3 previous months).")
    else:
        # ---- Predict next month spend ----
        try:
            pred_spend = predict_next_month_spend(models["spend"], user_monthly)
            st.metric("Predicted next-month spend", f"₹{pred_spend:,.2f}")
        except Exception as e:
            st.error(f"Spend Forecast Error: {e}")

        # ---- Predict risk ----
        try:
            risk_result = predict_risk(models["risk"], user_monthly)
            risk_flag = risk_result.get("risk_label")
            risk_prob = risk_result.get("risk_prob")

            if risk_flag is None:
                st.metric("Overspend Risk", "Not Available")
            else:
                risk_text = "🔴 HIGH RISK" if risk_flag == 1 else "🟢 LOW RISK"
                st.metric(
                    "Overspend Risk",
                    f"{risk_text} ({risk_prob:.2f})" if risk_prob is not None else risk_text
                )

        except Exception as e:
            st.error(f"Risk Prediction Error: {e}")
            risk_flag = None

        # ---- Budget Suggestion ----
        try:
            median_income = df[(df["user_id"] == user) & (df["category"] == "Salary")]["amount"].median()
            if pred_spend is not None:
                if not np.isnan(median_income):
                    suggested_budget = min(0.8 * pred_spend, 0.6 * median_income)
                else:
                    suggested_budget = 0.8 * pred_spend

                st.write("Suggested budget for next month:", f"₹{suggested_budget:,.2f}")
        except Exception as e:
            st.error(f"Budget Calculation Error: {e}")

    # -------------------- Generate AI Summary --------------------
    def generate_summary(user, user_monthly, pred_spend, risk_flag, suggested_budget):
        avg = user_monthly["month_spend"].tail(3).mean()
        last = user_monthly["month_spend"].iloc[-1]

        summary = f"""
        Monthly Summary for User {user}:

        - Average monthly spending (last 3 months): ₹{avg:,.2f}
        - Last month spend: ₹{last:,.2f}
        - Predicted next month spend: ₹{pred_spend:,.2f}
        - Overspend risk: {'HIGH' if risk_flag == 1 else 'LOW'}
        - Suggested monthly budget: ₹{suggested_budget:,.2f}
        """
        return summary

    summary = "Not enough data available to generate a summary."

    if (
        len(user_monthly) > 0 and
        pred_spend is not None and
        risk_flag is not None and
        suggested_budget is not None
    ):
        summary = generate_summary(user, user_monthly, pred_spend, risk_flag, suggested_budget)

        st.subheader("AI-Generated Monthly Summary")
        st.write(summary)

    # -------------------- SUMMARY EXPORT --------------------
    st.sidebar.header("Export")
    st.sidebar.download_button(
        label="Download Summary as TXT",
        data=summary,
        file_name=f"user_{user}_summary.txt",
        mime="text/plain"
    )

# ========================= END PART 3/5 =========================
