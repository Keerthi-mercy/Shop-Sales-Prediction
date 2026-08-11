# Predictive Analytics Using Historical Data
### Shop Sales Forecasting with Linear Regression

## Objective
Build a predictive model to forecast future shop sales trends based on 2 years of historical daily sales data.

## Dataset
- **Source:** Simulated daily shop sales data (Jan 2024 – Dec 2025, 731 days)
- **Columns:** `Date`, `Sales`
- **Characteristics:** Includes an upward growth trend, seasonal fluctuation (higher sales in festive months), weekend sales boosts, and natural random noise — designed to resemble real-world retail data.

## Steps Performed

### 1. Data Cleaning & Preprocessing (`step2_clean.py`)
- Converted the `Date` column to proper datetime format
- Identified 10 missing `Sales` values (out of 731 rows)
- Filled missing values using linear interpolation between neighboring days
- Saved the cleaned dataset as `shop_sales_clean.csv`

### 2. Feature Engineering (`step3_train_model.py`)
Since raw dates aren't usable by a regression model, the following numeric features were engineered:
- **DaysSinceStart** — captures the overall growth trend over time
- **DayOfWeek** — captures the weekly pattern (higher sales on weekends)
- **MonthSin / MonthCos** — cyclical (sine/cosine) encoding of month, so that December and January are treated as adjacent in time rather than numerically far apart

### 3. Model Training
- **Algorithm:** Linear Regression (scikit-learn)
- **Train/test split:** 80% training, 20% testing (chronological split, not shuffled, to simulate real forecasting)

### 4. Model Evaluation
| Metric | Value |
|---|---|
| Mean Absolute Error (MAE) | ~66.7 units |
| R² Score | ~0.756 |

An initial version of the model (using raw month numbers instead of cyclical encoding) performed poorly on the holiday test period (R² = -0.698). Switching to sine/cosine month encoding significantly improved performance, since it correctly represents the repeating nature of seasons.

### 5. Visualization (`step4_visualize.py`)
Two plots were generated to evaluate the model visually:

**Actual vs Predicted Sales (Test Period)**
![Actual vs Predicted](actual_vs_predicted.png)

**Full Sales History with Predictions**
![Full History with Predictions](full_history_with_predictions.png)

## Key Learnings / Expected Outcome
- Practical experience with regression-based forecasting
- Understanding of trend and seasonal patterns in time-series data
- Importance of proper feature engineering (cyclical encoding) for date-based features
- Data-driven evaluation using MAE and R² metrics

## Tools Used
- Python 3.12
- pandas, numpy — data handling
- scikit-learn — model training & evaluation
- matplotlib — visualization
- PyCharm — development environment

## Files in this project
| File | Purpose |
|---|---|
| `shop_sales.csv` | Original raw dataset |
| `shop_sales_clean.csv` | Cleaned dataset (missing values handled) |
| `step1_explore.py` | Initial data exploration |
| `step2_clean.py` | Data cleaning / preprocessing |
| `step3_train_model.py` | Feature engineering, model training & evaluation |
| `step4_visualize.py` | Visualization of predictions |
| `actual_vs_predicted.png` | Output graph — test period comparison |
| `full_history_with_predictions.png` | Output graph — full history with predictions |