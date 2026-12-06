
import pandas as pd
import numpy as np

# Configuration
rng = np.random.default_rng(42)
n = 50000

# Generate leads
df = pd.DataFrame({
    "Lead_ID": range(1, n + 1),

    "Lead_Date": pd.Timestamp("2025-01-01")
    + pd.to_timedelta(
        rng.integers(0, 700, n), unit="D"
    ),

    "Lead_Source": rng.choice(
        ["Organic", "Referral",
         "Paid Search", "Social Media"],
        n,
        p=[0.20, 0.10, 0.35, 0.35]
    ),

    "Speed_to_Lead_Minutes":
        rng.integers(1, 180, n),

    "Contact_Attempts":
        rng.integers(1, 10, n),

    "Sales_Advisor": rng.choice(
        [f"Advisor_{i:02d}" for i in range(1, 21)],
        n
    ),

    "Product": rng.choice(
        ["Product A", "Product B", "Product C"],
        n
    ),

    "Campaign": rng.choice(
        ["Campaign A", "Campaign B", "Campaign C"],
        n
    )
})

# Customer contact
contact_probability = np.clip(
    0.85 - df["Speed_to_Lead_Minutes"] / 500,
    0.2, 0.9
)

df["Contacted"] = rng.binomial(
    1, contact_probability
)

# Sales conversion
conversion_rates = {
    "Organic": 0.09,
    "Referral": 0.08,
    "Paid Search": 0.06,
    "Social Media": 0.035
}

probability = (
    df["Lead_Source"].map(conversion_rates)
    * np.exp(-df["Speed_to_Lead_Minutes"] / 300)
)

df["Converted"] = (
    df["Contacted"]
    * rng.binomial(1, probability)
)

# Sales revenue
df["Sale_Value"] = (
    df["Converted"]
    * rng.integers(300, 801, n)
)

df["Acquisition_Cost"] = rng.integers(
    5, 25, n
)

# Payment methods
df["Payment_Method"] = rng.choice(
    ["Credit Card", "Visa Debit", "Bank Debit"],
    n,
    p=[0.50, 0.30, 0.20]
)

# Payment risk
payment_risk = {
    "Credit Card": 0.05,
    "Visa Debit": 0.18,
    "Bank Debit": 0.12
}

risk = df["Payment_Method"].map(payment_risk)

risk += np.where(
    df["Lead_Source"] == "Social Media",
    0.06, 0
)

df["Payment_Failed"] = (
    df["Converted"]
    * rng.binomial(1, risk)
)

# Collected revenue
df["Collected_Revenue"] = (
    df["Sale_Value"]
    * (1 - df["Payment_Failed"])
)

# Payment methods are unknown for non-buyers
df.loc[
    df["Converted"] == 0,
    "Payment_Method"
] = "Not Applicable"

# Validate data
assert df["Lead_ID"].is_unique
assert df.isnull().sum().sum() == 0
assert (df["Converted"] <= df["Contacted"]).all()
assert (df["Payment_Failed"] <= df["Converted"]).all()

# Export dataset
df.to_csv("sales_data.csv", index=False)

# Performance summary
print("Dataset generated successfully")
print("Dataset dimensions:", df.shape)
print("Total leads:", len(df))
print("Total sales:", df["Converted"].sum())
print("Conversion rate:",
      round(df["Converted"].mean() * 100, 2), "%")
print("Booked revenue:",
      df["Sale_Value"].sum())
print("Collected revenue:",
      df["Collected_Revenue"].sum())

print(df.head())
