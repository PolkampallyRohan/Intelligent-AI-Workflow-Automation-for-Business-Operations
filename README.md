# AI-Driven Operational Workflow Automation System

An AI-powered prototype that automates enterprise workflow monitoring using predictive analytics, automated alert generation, KPI tracking, and intelligent decision support.

## Features

- Predictive risk assessment using a Random Forest classifier
- Enterprise workflow monitoring
- Automated alert generation for high-risk workflows
- KPI tracking and operational reporting
- AI-assisted decision support recommendations
- Interactive Streamlit dashboard
- Exportable alerts, predictions, and KPI reports

## Project Structure

```
ai-ops-workflow-automation/
│
├── data/
│   └── workflows.csv
├── models/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── automation_engine.py
├── train_model.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
git clone <repository-url>
cd ai-ops-workflow-automation

pip install -r requirements.txt
```

## Train the Predictive Model

```bash
python train_model.py
```

This trains a Random Forest classifier and stores the model locally in the `models/` directory.

## Run the Automation Engine

```bash
python automation_engine.py
```

Outputs generated:

- `workflow_predictions.csv`
- `alerts.csv`
- `kpi_report.json`

## Launch the Dashboard

```bash
streamlit run app.py
```

The dashboard provides:

- Workflow monitoring
- Predicted risk levels
- Operational KPIs
- Automated alerts
- AI-based decision support recommendations

## Machine Learning

The system uses a **RandomForestClassifier** trained on historical workflow characteristics including:

- SLA duration
- Elapsed processing time
- Manual processing steps
- Automation score
- Error count
- Rework count
- Workflow volume
- Average handling time

The trained model predicts workflow risk, enabling proactive operational automation.

## Sample Outputs

- Workflow risk predictions
- Automated alerts
- KPI summary report
- Streamlit monitoring dashboard

## Technologies

- Python
- Pandas
- Scikit-learn
- Joblib
- Streamlit

## Future Improvements

- Real-time workflow ingestion
- Integration with enterprise workflow tools
- LLM-generated executive summaries
- Email and Slack alert notifications
- Time-series forecasting for workload planning