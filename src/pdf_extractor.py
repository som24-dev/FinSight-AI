import pdfplumber
import re
import pandas as pd
from datetime import datetime

from src.helpers.text_cleanup import clean_merchant_name
from src.helpers.upi_extractor import extract_upi_id, extract_time


# =====================================================================
# 1. READ PDF TEXT
# =====================================================================

def extract_pdf_text(pdf_path: str) -> str:
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


# =====================================================================
# 2. IDENTIFY PDF TYPE (GPay / PhonePe / Paytm / Bank)
# =====================================================================

def detect_pdf_type(text: str) -> str:
    text_lower = text.lower()

    if "upitransactionid" in text_lower:
        return "gpay"

    # fallback
    return "gpay"


# =====================================================================
# 3. GPAY PARSER (Optimized for your real PDFs)
# =====================================================================

def parse_gpay(text: str):
    """
    Parses GPay PDFs — supports:
    ✔ Merged merchant names
    ✔ Random spaces in 'Paidto', 'Receivedfrom'
    ✔ ₹ compressed with text
    """

    s = text.replace("\n", " ")

    # Normalize badly formatted segments
    s = s.replace("Paidto", " Paid to ")
    s = s.replace("Paidby", " Paid by ")
    s = s.replace("Receivedfrom", " Received from ")
    s = s.replace("UPITransactionID", " UPI Transaction ID ")
    s = s.replace("₹", " ₹ ")
    s = re.sub(r"\s+", " ", s)

    # Regex for date + merchant + amount
    pattern = re.compile(
        r"(\d{2}[A-Za-z]{3},\d{4})(.*?)₹\s*([\d,]+(?:\.\d+)?)",
        re.DOTALL
    )

    transactions = []

    for m in pattern.finditer(s):
        date_raw = m.group(1)
        desc_raw = m.group(2)
        amount_raw = m.group(3)

        # Parse date
        try:
            date = datetime.strptime(date_raw, "%d%b,%Y").date()
        except:
            continue

        desc = " ".join(desc_raw.split())

        # Extract time (if exists)
        txn_time = extract_time(desc)
        if txn_time:
            timestamp = datetime.combine(date, txn_time.time())
        else:
            timestamp = datetime.combine(date, datetime.min.time())

        # Extract UPI ID
        upi_id = extract_upi_id(desc)

        # Determine transaction type
        if "Received from" in desc:
            ttype = "credit"
        else:
            ttype = "debit"

        # Clean merchant name
        merchant = desc.replace("Paid to", "") \
                       .replace("Paid by", "") \
                       .replace("Received from", "") \
                       .strip()
        merchant = clean_merchant_name(merchant)

        # Amount
        amount = float(amount_raw.replace(",", ""))

        transactions.append({
            "date": date,
            "timestamp": timestamp,
            "merchant": merchant,
            "amount": amount,
            "upi_id": upi_id,
            "type": ttype,
            "mode": "UPI"
        })

    return transactions


# =====================================================================
# 4. PHONEPE PARSER
# =====================================================================

phonepe_pattern = re.compile(
    r"(\d{2}-\d{2}-\d{4})\s+(.+?)\s+(?:₹|INR)\s*([\d,]+\.?\d*)"
)

def parse_phonepe(text: str):
    transactions = []
    matches = phonepe_pattern.findall(text)

    for date_str, desc, amount in matches:
        date = datetime.strptime(date_str, "%d-%m-%Y").date()
        amount = float(amount.replace(",", ""))

        transactions.append({
            "date": date,
            "timestamp": datetime.combine(date, datetime.min.time()),
            "merchant": clean_merchant_name(desc),
            "amount": amount,
            "upi_id": None,
            "type": "debit",
            "mode": "UPI"
        })

    return transactions


# =====================================================================
# 5. PAYTM PARSER
# =====================================================================

paytm_pattern = re.compile(
    r"(\d{2}/\d{2}/\d{4})\s+(.+?)\s+(?:₹|INR)\s*([\d,]+\.?\d*)"
)

def parse_paytm(text: str):
    transactions = []
    matches = paytm_pattern.findall(text)

    for date_str, desc, amount in matches:
        date = datetime.strptime(date_str, "%d/%m/%Y").date()
        amount = float(amount.replace(",", ""))

        transactions.append({
            "date": date,
            "timestamp": datetime.combine(date, datetime.min.time()),
            "merchant": clean_merchant_name(desc),
            "amount": amount,
            "upi_id": None,
            "type": "debit",
            "mode": "UPI"
        })

    return transactions


# =====================================================================
# 6. BANK STATEMENT PARSER
# =====================================================================

bank_pattern = re.compile(
    r"(\d{2}-\d{2}-\d{4})\s+(.+?)\s+(CR|DR)\s+(?:₹|INR)\s*([\d,]+\.?\d*)"
)

def parse_bank(text: str):
    transactions = []
    matches = bank_pattern.findall(text)

    for date_str, desc, crdr, amount in matches:
        date = datetime.strptime(date_str, "%d-%m-%Y").date()
        amount = float(amount.replace(",", ""))

        txn_type = "credit" if crdr.lower() == "cr" else "debit"

        transactions.append({
            "date": date,
            "timestamp": datetime.combine(date, datetime.min.time()),
            "merchant": clean_merchant_name(desc),
            "amount": amount,
            "upi_id": None,
            "type": txn_type,
            "mode": "BANK"
        })

    return transactions


# =====================================================================
# 7. UNIVERSAL PARSER
# =====================================================================

def parse_transactions(text: str):
    pdf_type = detect_pdf_type(text)

    if pdf_type == "gpay":
        return parse_gpay(text)
    elif pdf_type == "phonepe":
        return parse_phonepe(text)
    elif pdf_type == "paytm":
        return parse_paytm(text)
    elif pdf_type == "bank":
        return parse_bank(text)
    else:
        return []


# =====================================================================
# 8. CONVERT TO DATAFRAME
# =====================================================================

def to_dataframe(parsed_list):
    if not parsed_list:
        return pd.DataFrame(
            columns=["date", "timestamp", "merchant", "amount", "upi_id", "type", "mode"]
        )

    df = pd.DataFrame(parsed_list)
    df = df.sort_values(by="timestamp")
    return df.reset_index(drop=True)


# =====================================================================
# 9. MAIN PIPELINE FUNCTION
# =====================================================================

def extract_transactions_from_pdf(pdf_path: str) -> pd.DataFrame:
    raw_text = extract_pdf_text(pdf_path)

    parsed = parse_transactions(raw_text)
    df = to_dataframe(parsed)
    return df
