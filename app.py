import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from automation_engine import (
    DATA_PATH,
    load_model,
    classify_risk,
    recommend_action,
    generate_alert,
    build_kpis,
)


st.set_page_config(page_title="AI Ops Workflow Automation", layout="wide")

st.title("AI-Driven Operational Automation System")

st.write(
    "This dashboard monitors enterprise workflows, uses a trained machine learning model "
    "to predict operational risk, generates automated alerts, tracks KPIs, and recommends "
    "process improvements."
)

df = pd.read_csv(DATA_PATH)
model, feature_columns = load_model()

risk_probabilities = model.predict_proba(df[feature_columns])[:, 1]

df["risk_score"] = [round(float(probability), 2) for probability in risk_probabilities]
df["risk_level"] = df["risk_score"].apply(classify_risk)
df["recommended_action"] = df.apply(recommend_action, axis=1)
df["alert_message"] = df.apply(generate_alert, axis=1)

kpis = build_kpis(df)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Workflows", kpis["total_workflows"])
col2.metric("Delayed Workflows", kpis["delayed_workflows"])
col3.metric("High-Risk Workflows", kpis["high_risk_workflows"])
col4.metric("Avg Predicted Risk", kpis["average_risk_score"])

st.caption("Predictive model: RandomForestClassifier")

st.subheader("Operational Analytics")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("**Workflow Risk Distribution**")

    risk_counts = df["risk_level"].value_counts()

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(risk_counts.index, risk_counts.values)
    ax.set_ylabel("Workflows")
    ax.set_xlabel("Risk Level")
    st.pyplot(fig)
    plt.close(fig)

with chart_col2:
    st.markdown("**Workflow Status Distribution**")

    status_counts = df["status"].value_counts()

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.pie(
        status_counts.values,
        labels=status_counts.index,
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.axis("equal")
    st.pyplot(fig)
    plt.close(fig)

st.markdown("**Average Predicted Risk by Department**")

department_risk = (
    df.groupby("department")["risk_score"]
    .mean()
    .sort_values(ascending=False)
)

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(department_risk.index, department_risk.values)
ax.set_ylabel("Average Risk Score")
ax.tick_params(axis="x", rotation=35)

st.pyplot(fig)
plt.close(fig)

st.subheader("Workflow Monitoring")

department_filter = st.selectbox(
    "Filter by department",
    ["All"] + sorted(df["department"].unique().tolist()),
)

risk_filter = st.selectbox(
    "Filter by risk level",
    ["All", "high", "medium", "low"],
)

filtered_df = df.copy()

if department_filter != "All":
    filtered_df = filtered_df[filtered_df["department"] == department_filter]

if risk_filter != "All":
    filtered_df = filtered_df[filtered_df["risk_level"] == risk_filter]

st.dataframe(
    filtered_df[
        [
            "workflow_id",
            "department",
            "process_name",
            "priority",
            "status",
            "sla_hours",
            "elapsed_hours",
            "risk_score",
            "risk_level",
            "recommended_action",
        ]
    ],
    use_container_width=True,
)

st.subheader("Automated Alerts")

alerts = df[df["alert_message"] != ""]

if alerts.empty:
    st.success("No active alerts.")
else:
    st.warning(f"{len(alerts)} active alerts detected.")
    st.dataframe(
        alerts[
            [
                "workflow_id",
                "department",
                "process_name",
                "priority",
                "risk_score",
                "risk_level",
                "alert_message",
                "recommended_action",
            ]
        ],
        use_container_width=True,
    )

st.subheader("KPI Report")
st.json(kpis)

st.subheader("Decision Support Summary")

if alerts.empty:
    st.write("No urgent workflow actions recommended at this time.")
else:
    for _, row in alerts.iterrows():
        st.write(
            f"**{row['workflow_id']} - {row['process_name']}**: "
            f"{row['recommended_action']}"
        )