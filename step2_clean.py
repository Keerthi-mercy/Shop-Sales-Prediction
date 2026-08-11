import pandas as pd

# Load the data
df = pd.read_csv("shop_sales.csv")

# Convert the "Date" column from plain text into an actual date type
# This lets us sort by date and extract things like day-of-week later
df["Date"] = pd.to_datetime(df["Date"])

# Sort by date just to be safe (should already be sorted, but good habit)
df = df.sort_values("Date")

# Fill missing Sales values by interpolating between known neighboring values
df["Sales"] = df["Sales"].interpolate()

# Double check: are there any missing values left?
print("Missing values after cleaning:", df["Sales"].isna().sum())

# Save the cleaned data to a new file, so we don't touch the original
df.to_csv("shop_sales_clean.csv", index=False)
print("Saved cleaned file as shop_sales_clean.csv")