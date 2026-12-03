
import pandas as pd

df = pd.read_csv("data/raw_tickets.csv")

print("First 5 records:")
print(df.head())

print("\nTotal tickets:", len(df))

print("\nDataset columns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())
