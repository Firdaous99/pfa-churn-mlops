import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

RAW_PATH = Path("data/raw/telco_churn.csv")
PROCESSED_DIR = Path("data/processed")
TARGET = "Churn"
ID_COL = "customerID"


def load_raw_data(path=RAW_PATH):
    return pd.read_csv(path)


def clean_data(df):
    df = df.copy()
    # Convertit TotalCharges en nombre, remplace les vides par 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    df = df.drop_duplicates()
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])
    return df


def encode_features(df):
    df = df.copy()
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})

    binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for col in binary_cols:
        df[col] = df[col].map({"No": 0, "Yes": 1})

    df["gender"] = df["gender"].map({"Male": 0, "Female": 1})

    multi_cat_cols = [
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaymentMethod",
    ]
    df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)

    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)
    return df


def split_data(df, test_size=0.15, val_size=0.15, random_state=42):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(test_size + val_size), stratify=y, random_state=random_state
    )
    relative_val = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - relative_val), stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def save_processed(X_train, X_val, X_test, y_train, y_val, y_test, out_dir=PROCESSED_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{TARGET: y_train}).to_csv(out_dir / "train.csv", index=False)
    X_val.assign(**{TARGET: y_val}).to_csv(out_dir / "val.csv", index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(out_dir / "test.csv", index=False)
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")


if __name__ == "__main__":
    df_raw = load_raw_data()
    df_clean = clean_data(df_raw)
    df_encoded = encode_features(df_clean)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df_encoded)
    save_processed(X_train, X_val, X_test, y_train, y_val, y_test)
    print("Terminé.")