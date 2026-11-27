
import pandas as pd
from pathlib import Path

# Input files
POSITIVE_FILE = "sp4-posi"
NEGATIVE_FILE = "sp4-nega"

# Output file
OUTPUT_FILE = "train_80_with_ID.csv"

# Standard 20 amino acids
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

# Generate 80 feature names
FEATURES = [
    f"{aa}_part{part}"
    for part in range(1, 5)
    for aa in AMINO_ACIDS
]


def load_split4(filename, label):

    path = Path(filename)

    if not path.is_file():
        raise FileNotFoundError(
            f"File not found: {filename}\n"
            "Check the filename and current directory."
        )

    # Read file and ignore comment lines
    df = pd.read_csv(
        path,
        comment="#",
        header=None,
        skipinitialspace=True
    )

    # Remove completely empty rows and columns
    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")

    # Handle trailing comma
    if df.shape[1] == 81 and df.iloc[:, -1].isna().all():
        df = df.iloc[:, :-1]

    # Check number of features
    if df.shape[1] != 80:
        raise ValueError(
            f"{filename}: expected 80 Split-4 features, "
            f"but found {df.shape[1]} columns."
        )

    # Convert values to numeric
    df = df.apply(pd.to_numeric, errors="raise")

    # Assign feature names
    df.columns = FEATURES

    # Generate Sample_ID
    prefix = "POS" if label == 1 else "NEG"

    df.insert(
        0,
        "Sample_ID",
        [f"{prefix}_{i}" for i in range(1, len(df) + 1)]
    )

    # Check missing values
    if df[FEATURES].isna().any().any():
        raise ValueError(
            f"Missing values found in {filename}."
        )

    # Check composition percentages
    if not df[FEATURES].apply(
        lambda col: col.between(0, 100).all()
    ).all():
        raise ValueError(
            f"Values outside 0-100 found in {filename}."
        )

    # Assign class label
    df["Label"] = label

    print(f"\nFile: {filename}")
    print(f"Number of peptides: {len(df)}")
    print(f"Number of features: {len(FEATURES)}")
    print(f"Class label: {label}")

    return df


# Load positive and negative datasets
positive = load_split4(POSITIVE_FILE, 1)
negative = load_split4(NEGATIVE_FILE, -1)

# Combine both classes
combined = pd.concat(
    [positive, negative],
    ignore_index=True
)

# Check duplicate Sample_ID
if combined["Sample_ID"].duplicated().any():
    raise ValueError("Duplicate Sample_ID values found.")

# Save combined dataset
combined.to_csv(OUTPUT_FILE, index=False)

# Display summary
print("\n" + "=" * 50)
print("SPLIT-4 DATASET CREATED SUCCESSFULLY")
print("=" * 50)

print("Dataset shape:", combined.shape)

print("\nClass distribution:")
print(combined["Label"].value_counts())

print("\nFirst five rows:")
print(combined.head())

print("\nFirst five feature names:")
print(combined.columns[1:6].tolist())

print("\nLast five feature names:")
print(combined.columns[-6:-1].tolist())

print("\nSaved as:", OUTPUT_FILE)
