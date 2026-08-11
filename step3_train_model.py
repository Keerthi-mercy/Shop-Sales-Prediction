import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load our cleaned data
df = pd.read_csv("shop_sales_clean.csv")
df["Date"] = pd.to_datetime(df["Date"])

# --- Turn the date into number features the model can learn from ---

# 1. Days since the start (captures the growth trend)
df["DaysSinceStart"] = (df["Date"] - df["Date"].min()).dt.days

# 2. Day of week: Monday=0 ... Sunday=6 (captures weekend boosts)
df["DayOfWeek"] = df["Date"].dt.dayofweek

# 3. Month, but as a smooth "wave" instead of a plain number
#    This tells the model December and January are close together (season wraps around)
df["MonthSin"] = np.sin(2 * np.pi * df["Date"].dt.month / 12)
df["MonthCos"] = np.cos(2 * np.pi * df["Date"].dt.month / 12)

# These are the "inputs" (features) the model will learn from
X = df[["DaysSinceStart", "DayOfWeek", "MonthSin", "MonthCos"]]

# This is the "answer" we want it to predict
y = df["Sales"]

# --- Split data into training set and testing set ---
# We train on 80% of the data, and test on the remaining 20%
# (the model NEVER sees the test data while learning - that's how we check if it really learned, or just memorized)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False  # shuffle=False keeps dates in order
)

# --- Create and train the model ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- Make predictions on the test set (data it has NEVER seen) ---
predictions = model.predict(X_test)

# --- Check how good the predictions were ---
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Average prediction error: {mae:.2f} units of sales")
print(f"R² score (0 to 1, higher = better): {r2:.3f}")

# Show a few actual vs predicted side by side
comparison = pd.DataFrame({
    "Actual": y_test.values[:10],
    "Predicted": predictions[:10].round(1)
})
print("\nSample comparison:")
print(comparison)