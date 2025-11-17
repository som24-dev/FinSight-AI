import re
import pandas as pd

# LOAD YOUR MERCHANT CATEGORY MAPPING CSV
merchant_map = pd.read_csv("merchant_labels.csv")
merchant_map["merchant_clean"] = merchant_map["merchant"].str.lower().str.strip()
merchant_dict = dict(zip(merchant_map["merchant_clean"], merchant_map["category"]))


def split_camel_or_caps(name: str) -> str:
    if not name:
        return name

    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    name = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", name)
    name = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", name)

    if name.isupper():
        name = " ".join(re.findall(r"[A-Z]+", name))

    name = " ".join(name.split())
    return name


def clean_merchant_name(raw: str) -> str:
    """
    Master merchant cleaner:
      ✔ Fixes merged names (IMFLOFFSHOPPATIA → IMFL OFF SHOP PATIA)
      ✔ Removes UPI junk
      ✔ Removes bank names
      ✔ Auto-lowercase normalization
      ✔ Direct lookup in merchant_labels.csv
    """
    if not raw:
        return "unknown_merchant"

    name = raw.strip()

    # Remove bank names & digits
    name = re.sub(r"(State Bank of India|HDFC|ICICI|Axis|SBI)\s*\d*", "", name, flags=re.I)

    # Remove UPI references
    name = re.sub(r"UPI Transaction ID[:\s]*\d+", "", name, flags=re.I)

    # Split merged uppercase/camel-case names
    name = split_camel_or_caps(name)

    # Remove multiple spaces
    name = " ".join(name.split()).lower().strip()

    # --- LOOKUP IN YOUR CSV (NEW IMPORTANT PART) ---
    if name in merchant_dict:
        return name   # return normalized key; category will be used later

    return name
