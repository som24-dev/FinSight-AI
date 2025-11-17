import re
from datetime import datetime

def extract_upi_id(desc: str):
    """
    Extracts UPI Transaction ID: 564023024977
    """
    m = re.search(r"UPI Transaction ID[: ]+(\d+)", desc)
    return m.group(1) if m else None


def extract_time(text_block: str):
    """
    Extracts time like 10:54AM, 03:19PM from descriptions.
    Returns 24-hour time like 10:54 or 15:19.
    """
    m = re.search(r"(\d{1,2}:\d{2})(AM|PM)", text_block, flags=re.I)
    if not m:
        return None

    raw_time = m.group(1)
    am_pm = m.group(2).upper()

    # Convert to 24 hour format
    t = datetime.strptime(raw_time + am_pm, "%I:%M%p")
    return t
