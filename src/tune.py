import pandas as pd
import mlflow
import mlflow.sklearn
import mlflow.xgboost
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
EXPERIMENT_NAME = "churn_prediction"

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def load_train_val():
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    val = pd.read_csv(PROCESSED_DIR / "val.csv")
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]
    X_val = val.drop(columns=[TARGET])
    y_val = val[TARGET]
    return X_train, y_train, X_val, y_val


def evaluate(model, X_val, y_val):
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    return {
        "precision": precision_score(y_val, y_pred),
        "recall": recall_score(y_val, y_pred),
        "f1_score": f1_score(y_val, y_pred),
        "auc": roc_auc_score(y_val, y_proba),
    }


def log_run(run_name, model, params, metrics, X_train):
    """Enregistre un run complet dans MLflow : paramètres, métriques, modèle."""
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if isinstance(model, XGBClassifier):
            mlflow.xgboost.log_model(
                model,
                name="model",
                input_example=X_train.iloc[:5],
            )
        else:
            mlflow.sklearn.log_model(
                model,
                name="model",
                input_example=X_train.iloc[:5],
            )
    print(f"Run '{run_name}' enregistré — F1: {metrics['f1_score']:.4f}, AUC: {metrics['auc']:.4f}")


def run_baseline_logreg(X_train, y_train, X_val, y_val):
    """Régression logistique : baseline, non optimisée (confirmé par l'encadrante)."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(solver="lbfgs", max_iter=5000, random_state=42)),
    ])
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_val, y_val)
    params = {"model_type": "LogisticRegression", "solver": "lbfgs", "max_iter": 5000}
    log_run("logreg_baseline", model, params, metrics, X_train)
    return model, metrics


def run_tuned_random_forest(X_train, y_train, X_val, y_val):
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
    best_model = grid.best_estimator_
    metrics = evaluate(best_model, X_val, y_val)
    metrics["best_cv_f1"] = grid.best_score_
    params = {"model_type": "RandomForest", **grid.best_params_}
    log_run("random_forest_tuned", best_model, params, metrics, X_train)
    print("Meilleurs paramètres Random Forest :", grid.best_params_)
    print("Meilleur F1 CV :", round(grid.best_score_, 4))
    return best_model, metrics


def run_tuned_xgboost(X_train, y_train, X_val, y_val):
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
    best_model = grid.best_estimator_
    metrics = evaluate(best_model, X_val, y_val)
    metrics["best_cv_f1"] = grid.best_score_
    params = {"model_type": "XGBoost", **{k: str(v) for k, v in grid.best_params_.items()}}
    log_run("xgboost_tuned", best_model, params, metrics, X_train)
    print("Meilleurs paramètres XGBoost :", grid.best_params_)
    print("Meilleur F1 CV :", round(grid.best_score_, 4))
    return best_model, metrics


if __name__ == "__main__":
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, y_train, X_val, y_val = load_train_val()

    print("=== Régression Logistique (baseline) ===")
    logreg_model, logreg_metrics = run_baseline_logreg(X_train, y_train, X_val, y_val)

    print("\n=== Random Forest (optimisé) ===")
    rf_model, rf_metrics = run_tuned_random_forest(X_train, y_train, X_val, y_val)

    print("\n=== XGBoost (optimisé) ===")
    xgb_model, xgb_metrics = run_tuned_xgboost(X_train, y_train, X_val, y_val)

    results = pd.DataFrame([
    {"Modèle": "Logistic Regression", **logreg_metrics},
    {"Modèle": "Random Forest", **rf_metrics},
    {"Modèle": "XGBoost", **xgb_metrics},
    ])

    results.to_csv("comparison.csv", index=False)

    best_model = results.loc[results["f1_score"].idxmax()]

    with mlflow.start_run(run_name="comparison"):

        mlflow.log_table(
            data=results,
            artifact_file="comparison.json"
        )

        mlflow.log_artifact("comparison.csv")
        mlflow.log_param("best_model", best_model["Modèle"])

    print("\n=== Tableau comparatif ===")
    print(results)

    print("\n=== Meilleur modèle ===")
    print(best_model)

    print("\n=== Tous les runs sont enregistrés dans MLflow ===")
    print("Lance 'mlflow ui' puis ouvre http://localhost:5000 pour les visualiser.")
