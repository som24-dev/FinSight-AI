def rule_based_category(merchant: str, amount: float):
    m = merchant.lower()

    if any(x in m for x in ["swiggy", "zomato", "food", "restaurant", "cafe"]):
        return "Food"

    if any(x in m for x in ["fuel", "filling station", "petrol", "smarttw", "reliance smart"]):
        return "Travel"

    if any(x in m for x in ["momo", "bakery", "snacks"]):
        return "Food"

    if any(x in m for x in ["google play", "play", "netflix", "prime", "hotstar", "spotify"]):
        return "Entertainment"

    if "reward" in m:
        return "Rewards"

    if any(x in m for x in ["store", "shop", "smart"]):
        return "Shopping"

    if "salary" in m:
        return "Income"

    if "loan" in m or "rent" in m:
        return "Bills"

    return "Others"
