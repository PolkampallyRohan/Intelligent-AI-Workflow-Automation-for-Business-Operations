import json
import os
import joblib
import pandas as pd


DATA_PATH = "data/workflows.csv"
OUTPUT_DIR = "outputs"
MODEL_PATH = "models/risk_model.pkl"
ALERTS_PATH = os.path.join(OUTPUT_DIR, "alerts.csv")
KPI_PATH = os.path.join(OUTPUT_DIR, "kpi_report.json")
PREDICTIONS_PATH = os.path.join(OUTPUT_DIR, "workflow_predictions.csv")


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model file not found. Run 'python train_model.py' before running the automation engine."
        )

    model_bundle = joblib.load(MODEL_PATH)
    return model_bundle["model"], model_bundle["feature_columns"]


def classify_risk(probability):
    if probability >= 0.75:
        return "high"
    if probability >= 0.45:
        return "medium"
    return "low"


def recommend_action(row):
    if row["risk_level"] == "high" and row["elapsed_hours"] > row["sla_hours"]:
        return "Escalate immediately and assign additional support."
    if row["error_count"] >= 3:
        return "Review error patterns and add validation checks."
    if row["automation_score"] < 0.35:
        return "Prioritize this workflow for automation."
    if row["manual_steps"] >= 9:
        return "Reduce manual handoffs and standardize approvals."
    if row["risk_level"] == "medium":
        return "Monitor closely and review workload distribution."
    return "Continue monitoring under normal operating procedure."


def generate_alert(row):
    if row["risk_level"] == "high":
        return f"High-risk workflow predicted: {row['workflow_id']} in {row['department']}."
    if row["elapsed_hours"] > row["sla_hours"]:
        return f"SLA breach detected: {row['workflow_id']} exceeded target time."
    return ""


def build_kpis(df):
    return {
        "total_workflows": int(len(df)),
        "completed_workflows": int((df["status"] == "Completed").sum()),
        "delayed_workflows": int((df["status"] == "Delayed").sum()),
        "high_risk_workflows": int((df["risk_level"] == "high").sum()),
        "medium_risk_workflows": int((df["risk_level"] == "medium").sum()),
        "low_risk_workflows": int((df["risk_level"] == "low").sum()),
        "average_risk_score": round(float(df["risk_score"].mean()), 2),
        "average_automation_score": round(float(df["automation_score"].mean()), 2),
        "average_handling_time_minutes": round(float(df["avg_handling_time_minutes"].mean()), 2),
        "total_errors": int(df["error_count"].sum()),
        "total_rework_items": int(df["rework_count"].sum()),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    model, feature_columns = load_model()

    risk_probabilities = model.predict_proba(df[feature_columns])[:, 1]

    df["risk_score"] = [round(float(probability), 2) for probability in risk_probabilities]
    df["risk_level"] = df["risk_score"].apply(classify_risk)
    df["recommended_action"] = df.apply(recommend_action, axis=1)
    df["alert_message"] = df.apply(generate_alert, axis=1)

    alerts = df[df["alert_message"] != ""][
        [
            "workflow_id",
            "department",
            "process_name",
            "priority",
            "status",
            "risk_score",
            "risk_level",
            "alert_message",
            "recommended_action",
        ]
    ]

    kpis = build_kpis(df)

    df.to_csv(PREDICTIONS_PATH, index=False)
    alerts.to_csv(ALERTS_PATH, index=False)

    with open(KPI_PATH, "w", encoding="utf-8") as f:
        json.dump(kpis, f, indent=4)

    print("AI Operational Automation System completed successfully.")
    print("Predictive model used: RandomForestClassifier")
    print(f"Processed workflows: {len(df)}")
    print(f"Generated alerts: {len(alerts)}")
    print(f"High-risk workflows: {kpis['high_risk_workflows']}")
    print(f"Average predicted risk score: {kpis['average_risk_score']}")
    print(f"Predictions saved to: {PREDICTIONS_PATH}")
    print(f"Alerts saved to: {ALERTS_PATH}")
    print(f"KPI report saved to: {KPI_PATH}")


if __name__ == "__main__":
    main()