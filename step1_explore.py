import pandas as pd

# Load the CSV file into a table (called a "DataFrame")
df = pd.read_csv("shop_sales.csv")

# Show the first 5 rows, just to peek at it
print(df.head())

# Show basic info: are there missing values? what data types?
print(df.info())