
import pandas as pd

df = pd.read_csv("data/processed_tickets.csv")

print("Total processed tickets:", len(df))

print("\nFirst 5 model_text values:")
print(df["model_text"].head())

print("\nDerived features:")
print(
    df[
        [
            "text_length",
            "word_count",
            "has_urgent_words"
        ]
    ].head()
)

print("\nMissing model_text values:")
print(df["model_text"].isnull().sum())

print("\nMissing derived features:")
print(df[
    ["text_length", "word_count", "has_urgent_words"]
].isnull().sum())
