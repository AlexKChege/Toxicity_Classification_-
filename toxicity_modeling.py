import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

DATA_PATH = Path(r"C:\Users\user\OneDrive - students.jkuat.ac.ke\Documents\Programmes\machineLearning\data.csv")
OUT_DIR = Path(r"C:\Users\user\OneDrive - students.jkuat.ac.ke\Documents\Playground")


def map_label(val: str) -> int:
    text = str(val).strip().lower()
    toxic_vals = {"toxic", "1", "true", "yes", "y", "positive"}
    nontoxic_vals = {"nontoxic", "non-toxic", "not toxic", "0", "false", "no", "n", "negative"}

    if text in toxic_vals:
        return 1
    if text in nontoxic_vals:
        return 0
    if "non" in text and "toxic" in text:
        return 0
    if "toxic" in text:
        return 1
    raise ValueError(f"Unrecognized class label: {val}")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    if "Class" not in df.columns:
        raise ValueError("Expected a 'Class' column in the dataset.")

    y = df["Class"].map(map_label)
    X_raw = df.drop(columns=["Class"])

    # Convert feature columns to numeric; non-numeric values become NaN.
    X = X_raw.apply(pd.to_numeric, errors="coerce")

    # Remove all-NaN columns.
    all_nan_cols = X.columns[X.isna().all()].tolist()
    if all_nan_cols:
        X = X.drop(columns=all_nan_cols)

    eda = {
        "rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "feature_columns": int(X.shape[1]),
        "dropped_all_nan_columns": int(len(all_nan_cols)),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_values": int(X.isna().sum().sum()),
        "missing_values_pct": float((X.isna().sum().sum() / (X.shape[0] * X.shape[1])) * 100),
        "class_distribution": {
            "Not Toxic (0)": int((y == 0).sum()),
            "Toxic (1)": int((y == 1).sum()),
        },
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    common_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold(threshold=0.0)),
    ]

    logistic_model = Pipeline(
        steps=common_steps
        + [
            ("scaler", StandardScaler()),
            (
                "selector",
                SelectFromModel(
                    estimator=LogisticRegression(
                        penalty="l1",
                        solver="liblinear",
                        C=0.2,
                        max_iter=4000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                    threshold="median",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    penalty="l2",
                    solver="liblinear",
                    C=1.0,
                    max_iter=4000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    rf_model = Pipeline(
        steps=common_steps
        + [
            (
                "selector",
                SelectFromModel(
                    estimator=RandomForestClassifier(
                        n_estimators=300,
                        random_state=42,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                    threshold="median",
                ),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=500,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    model_results = {}
    for name, model in {
        "Logistic Regression": logistic_model,
        "Random Forest": rf_model,
    }.items():
        cv_scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )
        model_results[name] = {
            metric: float(np.mean(cv_scores[f"test_{metric}"])) for metric in scoring
        }

    # Pick best by ROC-AUC, then F1 as tiebreaker.
    best_model_name = sorted(
        model_results.keys(),
        key=lambda n: (model_results[n]["roc_auc"], model_results[n]["f1"]),
        reverse=True,
    )[0]

    best_model = logistic_model if best_model_name == "Logistic Regression" else rf_model
    best_model.fit(X_train, y_train)

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    test_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }

    # Count selected features from the fitted selector.
    variance_support = best_model.named_steps["variance"].get_support()
    features_after_variance = X.columns[variance_support]
    selector_support = best_model.named_steps["selector"].get_support()
    selected_features = features_after_variance[selector_support].tolist()

    # Predict full dataset labels.
    full_proba = best_model.predict_proba(X)[:, 1]
    full_pred = (full_proba >= 0.5).astype(int)
    pred_labels = np.where(full_pred == 1, "Toxic", "Not Toxic")

    pred_df = pd.DataFrame(
        {
            "Actual_Class": np.where(y == 1, "Toxic", "Not Toxic"),
            "Predicted_Class": pred_labels,
            "Predicted_Probability_Toxic": full_proba,
        }
    )

    predictions_path = OUT_DIR / "toxicity_predictions.csv"
    pred_df.to_csv(predictions_path, index=False)

    selected_features_path = OUT_DIR / "selected_features.csv"
    pd.DataFrame({"feature": selected_features}).to_csv(selected_features_path, index=False)

    report = {
        "eda": eda,
        "cross_validation_mean_scores": model_results,
        "best_model": best_model_name,
        "selected_feature_count": int(len(selected_features)),
        "test_metrics": test_metrics,
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Not Toxic", "Toxic"], output_dict=True
        ),
        "output_files": {
            "predictions": str(predictions_path),
            "selected_features": str(selected_features_path),
        },
    }

    report_path = OUT_DIR / "toxicity_model_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== EDA ===")
    print(json.dumps(eda, indent=2))
    print("\n=== Cross-Validation Mean Scores ===")
    for model_name, scores in model_results.items():
        print(model_name)
        print({k: round(v, 4) for k, v in scores.items()})
    print(f"\nBest model: {best_model_name}")
    print("Test metrics:", {k: round(v, 4) for k, v in test_metrics.items()})
    print(f"Selected features: {len(selected_features)}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
