import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
TARGET = "Churn"

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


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


def get_baseline_logreg(X_train, y_train):
    """Régression logistique : reste la baseline, non optimisée (confirmé par l'encadrante)."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            solver="lbfgs",
            max_iter=5000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)
    return model


def tune_random_forest(X_train, y_train):
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [5, 10, None],
        "min_samples_split": [2, 5],
        "class_weight": [None, "balanced"],
    }
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid, scoring="f1", cv=cv, n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    print("Meilleurs paramètres Random Forest:", grid.best_params_)
    print("Meilleur F1 (CV):", round(grid.best_score_, 4))
    return grid.best_estimator_


def tune_xgboost(X_train, y_train):
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.1],
        "scale_pos_weight": [1, scale_pos_weight],
    }
    grid = GridSearchCV(
        XGBClassifier(random_state=42, eval_metric="logloss"),
        param_grid, scoring="f1", cv=cv, n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    print("Meilleurs paramètres XGBoost:", grid.best_params_)
    print("Meilleur F1 (CV):", round(grid.best_score_, 4))
    return grid.best_estimator_


if __name__ == "__main__":
    X_train, y_train, X_val, y_val = load_train_val()

    print("=== Régression Logistique (baseline, non optimisée) ===")
    best_logreg = get_baseline_logreg(X_train, y_train)

    print("\n=== Optimisation Random Forest ===")
    best_rf = tune_random_forest(X_train, y_train)

    print("\n=== Optimisation XGBoost ===")
    best_xgb = tune_xgboost(X_train, y_train)

    results = [
        evaluate(best_logreg, X_val, y_val, "Régression Logistique (baseline)"),
        evaluate(best_rf, X_val, y_val, "Random Forest (optimisé)"),
        evaluate(best_xgb, X_val, y_val, "XGBoost (optimisé)"),
    ]

    results_df = pd.DataFrame(results)
    print("\n=== Comparaison finale (validation set) ===")
    print(results_df.to_string(index=False))

    best_model = results_df.loc[results_df["F1-score"].idxmax()]
    print("\n=== Meilleur modèle ===")
    print(best_model)