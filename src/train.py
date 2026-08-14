import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
TARGET = "Churn"


def load_train_val():
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    val = pd.read_csv(PROCESSED_DIR / "val.csv")
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]
    X_val = val.drop(columns=[TARGET])
    y_val = val[TARGET]
    return X_train, y_train, X_val, y_val


def evaluate(model, X_val, y_val, name):
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    return {
        "Modèle": name,
        "Précision": precision_score(y_val, y_pred),
        "Rappel": recall_score(y_val, y_pred),
        "F1-score": f1_score(y_val, y_pred),
        "AUC": roc_auc_score(y_val, y_proba),
    }


def train_all_models():
    X_train, y_train, X_val, y_val = load_train_val()
    results = []

    # Modèle 1 : Régression logistique (baseline, paramètres par défaut)
    print("Entraînement Régression Logistique...")
    log_reg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            solver="lbfgs",
            max_iter=5000,
            random_state=42
      ))
    ])

    log_reg.fit(X_train, y_train)
    results.append(evaluate(log_reg, X_val, y_val, "Régression Logistique"))

    # Modèle 2 : Random Forest (paramètres par défaut)
    print("Entraînement Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    results.append(evaluate(rf, X_val, y_val, "Random Forest"))

    # Modèle 3 : XGBoost (paramètres par défaut)
    print("Entraînement XGBoost...")
    xgb = XGBClassifier(random_state=42, eval_metric="logloss")
    xgb.fit(X_train, y_train)
    results.append(evaluate(xgb, X_val, y_val, "XGBoost"))

    return pd.DataFrame(results)


if __name__ == "__main__":
    df_results = train_all_models()
    print("\n=== Comparaison des modèles bruts (validation set) ===")
    print(df_results.to_string(index=False))