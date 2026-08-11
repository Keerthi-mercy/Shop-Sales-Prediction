import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load and prepare data (same as before)
df = pd.read_csv("shop_sales_clean.csv")
df["Date"] = pd.to_datetime(df["Date"])

df["DaysSinceStart"] = (df["Date"] - df["Date"].min()).dt.days
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["MonthSin"] = np.sin(2 * np.pi * df["Date"].dt.month / 12)
df["MonthCos"] = np.cos(2 * np.pi * df["Date"].dt.month / 12)

X = df[["DaysSinceStart", "DayOfWeek", "MonthSin", "MonthCos"]]
y = df["Sales"]

# Keep the dates for plotting later
dates = df["Date"]

X_train, X_test, y_train, y_test, dates_train, dates_test = train_test_split(
    X, y, dates, test_size=0.2, shuffle=False
)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# --- Plot 1: Actual vs Predicted over time ---
plt.figure(figsize=(12, 5))
plt.plot(dates_test, y_test.values, label="Actual Sales", color="blue")
plt.plot(dates_test, predictions, label="Predicted Sales", color="red", linestyle="--")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.title("Actual vs Predicted Sales (Test Period)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()

# --- Plot 2: Full history with predictions tacked on at the end ---
plt.figure(figsize=(12, 5))
plt.plot(dates_train, y_train.values, label="Training Data (Actual)", color="gray")
plt.plot(dates_test, y_test.values, label="Test Data (Actual)", color="blue")
plt.plot(dates_test, predictions, label="Model Predictions", color="red", linestyle="--")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.title("Full Sales History with Model Predictions")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("full_history_with_predictions.png")
plt.show()

print("Graphs saved as actual_vs_predicted.png and full_history_with_predictions.png")