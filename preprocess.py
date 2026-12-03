import pandas as pd
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

RAW_DATA_PATH = BASE_DIR / "data/raw_tickets.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data/processed_tickets.csv"

REQUIRED_COLUMNS = [
    "ticket_id",
    "subject",
    "description",
    "priority",
    "channel",
    "category"
]

#loading and validating the dataset
def load_data():

    # Load the raw CSV file
    df = pd.read_csv(RAW_DATA_PATH)

    # Check whether all required columns exist
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    # Raise an error if columns are missing
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("Dataset loaded successfully!")

    return df


#text cleaning function

def clean_text(text):

    # Handle missing values
    if pd.isna(text):
        return ""

    # Convert text into lowercase
    text = str(text).lower()

    # Remove leading and trailing spaces
    text = text.strip()

    # Remove special characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Replace multiple spaces with one space
    text = re.sub(r"\s+", " ", text)

    return text

#handling missing values and normalizing categories

def handle_missing_values(df):

    # Fill missing subject and description
    df["subject"] = df["subject"].fillna("")
    df["description"] = df["description"].fillna("")

    # Fill missing priority and channel
    df["priority"] = df["priority"].fillna("medium")
    df["channel"] = df["channel"].fillna("portal")

    # Fill missing category
    df["category"] = df["category"].fillna("uncategorized")

    # Normalize categorical fields
    df["priority"] = df["priority"].astype(str).str.strip().str.lower()
    df["channel"] = df["channel"].astype(str).str.strip().str.lower()
    df["category"] = df["category"].astype(str).str.strip().str.lower()

    # Handle empty strings
    df["priority"] = df["priority"].replace("", "medium")
    df["channel"] = df["channel"].replace("", "portal")
    df["category"] = df["category"].replace("", "uncategorized")

    # Handle invalid priority values
    valid_priorities = ["low", "medium", "high", "critical"]
    df.loc[~df["priority"].isin(valid_priorities), "priority"] = "medium"

    # Handle invalid channel values
    valid_channels = ["email", "portal", "chat"]
    df.loc[~df["channel"].isin(valid_channels), "channel"] = "portal"

    return df


#Generate the model text

def create_model_text(df):

    # Clean subject
    df["subject"] = df["subject"].apply(clean_text)

    # Clean description
    df["description"] = df["description"].apply(clean_text)

    # Combine both fields
    df["model_text"] = (
        df["subject"] + " " + df["description"]
    ).str.strip()

    # Remove rows where both fields are empty
    df = df[df["model_text"] != ""].copy()

    return df

#generating derived feartures
def generate_features(df):

    # Feature 1: Total number of characters
    df["text_length"] = df["model_text"].str.len()

    # Feature 2: Total number of words
    df["word_count"] = df["model_text"].apply(
        lambda text: len(text.split())
    )

    # Feature 3: Check for urgent keywords
    urgent_words = [
        "urgent",
        "asap",
        "down",
        "error",
        "failed",
        "issue"
    ]

    df["has_urgent_words"] = df["model_text"].apply(
        lambda text: any(
            word in text.split()
            for word in urgent_words
        )
    )

    return df

# build the main preprocessing pipeline

def preprocess_data():

    # Step 1: Load raw data
    df = load_data()

    original_count = len(df)

    # Step 2: Handle missing values
    df = handle_missing_values(df)

    # Step 3: Clean text and create model_text
    df = create_model_text(df)

    # Step 4: Generate derived features
    df = generate_features(df)

    # Step 5: Save processed dataset
    df.to_csv(PROCESSED_DATA_PATH, index=False)

    # Step 6: Print summary
    print("\nPreprocessing completed!")
    print("Original records:", original_count)
    print("Processed records:", len(df))
    print("Removed records:", original_count - len(df))

    print("\nProcessed columns:")
    print(df.columns.tolist())

    print("\nFirst 5 processed tickets:")
    print(df.head())

    return df


if __name__ == "__main__":
    preprocess_data()
