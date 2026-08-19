import pandas as pd
from pathlib import Path
import sys

# Ajouter le dossier src au PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_prep import clean_data, encode_features


def test_clean_data_removes_missing_values():
    """
    Vérifie que clean_data :
    - convertit correctement TotalCharges en numérique,
    - supprime les valeurs manquantes,
    - supprime customerID.
    """
    df = pd.DataFrame({
        "customerID": ["1", "2", "3"],
        "TotalCharges": ["100.5", " ", "200.0"],
        "Churn": ["No", "Yes", "No"],
    })

    cleaned = clean_data(df)

    # Plus aucune valeur manquante
    assert cleaned.isnull().sum().sum() == 0

    # customerID supprimé
    assert "customerID" not in cleaned.columns


def test_encode_features_returns_numeric_columns():
    """
    Vérifie que toutes les variables catégorielles sont encodées.
    """
    df = pd.DataFrame({
        "gender": ["Male", "Female"],
        "SeniorCitizen": [0, 1],
        "Partner": ["Yes", "No"],
        "Dependents": ["No", "Yes"],
        "PhoneService": ["Yes", "No"],
        "MultipleLines": ["No", "Yes"],
        "InternetService": ["DSL", "Fiber optic"],
        "OnlineSecurity": ["No", "Yes"],
        "OnlineBackup": ["Yes", "No"],
        "DeviceProtection": ["No", "Yes"],
        "TechSupport": ["No", "No"],
        "StreamingTV": ["No", "Yes"],
        "StreamingMovies": ["No", "No"],
        "Contract": ["Month-to-month", "One year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": ["Electronic check", "Mailed check"],
        "Churn": ["No", "Yes"],
    })

    encoded = encode_features(df)

    # Toutes les colonnes doivent être numériques
    assert encoded.select_dtypes(include="object").empty


def test_processed_files_exist():
    """
    Vérifie que les jeux de données préparés existent.
    """
    processed_dir = Path(__file__).resolve().parent.parent / "data" / "processed"

    assert (processed_dir / "train.csv").exists()
    assert (processed_dir / "val.csv").exists()
    assert (processed_dir / "test.csv").exists()


def test_train_dataset_not_empty():
    """
    Vérifie que train.csv n'est pas vide.
    """
    train_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "processed"
        / "train.csv"
    )

    df = pd.read_csv(train_path)

    assert not df.empty


def test_train_data_has_no_missing_values():
    """
    Vérifie que train.csv ne contient aucune valeur manquante.
    """
    train_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "processed"
        / "train.csv"
    )

    df = pd.read_csv(train_path)

    assert df.isnull().sum().sum() == 0


def test_churn_target_is_binary():
    """
    Vérifie que la variable cible Churn est bien encodée en 0 et 1.
    """
    train_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "processed"
        / "train.csv"
    )

    df = pd.read_csv(train_path)

    assert set(df["Churn"].unique()).issubset({0, 1})


def test_train_dataset_has_columns():
    """
    Vérifie que les colonnes essentielles existent.
    """
    train_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "processed"
        / "train.csv"
    )

    df = pd.read_csv(train_path)

    assert "Churn" in df.columns
    assert len(df.columns) > 1