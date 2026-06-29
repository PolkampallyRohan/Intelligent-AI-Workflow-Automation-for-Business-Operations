import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


DATA_PATH = "data/workflows.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "risk_model.pkl")

FEATURE_COLUMNS = [
    "created_days_ago",
    "sla_hours",
    "elapsed_hours",
    "manual_steps",
    "automation_score",
    "error_count",
    "rework_count",
    "volume",
    "avg_handling_time_minutes",
]


def create_training_label(row):
    sla_breached = row["elapsed_hours"] > row["sla_hours"]
    operational_pressure = (
        row["error_count"] >= 2
        or row["rework_count"] >= 2
        or row["automation_score"] < 0.35
    )

    if row["status"] == "Delayed" or (sla_breached and operational_pressure):
        return 1

    return 0


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df["high_risk_label"] = df.apply(create_training_label, axis=1)

    X = df[FEATURE_COLUMNS]
    y = df["high_risk_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
        },
        MODEL_PATH,
    )

    print("Risk prediction model trained successfully.")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Accuracy: {accuracy:.2f}")
    print()
    print("Classification report:")
    print(classification_report(y_test, predictions))

    feature_importance = (
        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
    )

    print("\nTop predictive features:")
    print(feature_importance.to_string(index=False))

if __name__ == "__main__":
    main()