# FinSight AI – Financial Analytics & Intelligent Monitoring Platform

**FinSight AI** is an end-to-end financial analytics and machine learning platform built with Python, DuckDB, dbt and Streamlit. It transforms synthetic financial transaction data into interactive dashboards, customer and channel insights, anomaly detection results and explainable machine learning outputs.

🌐 **Live Demo:** [Explore FinSight AI](https://chaitanya-portfolio-cc3g2gmgjvd8t9jrqgdvy6.streamlit.app/)

## Dashboard Preview

## Dashboard Preview

### 1. Financial Analytics Dashboard

![FinSight AI Dashboard](projects/finsight-ai/docs/screenshots/dashboard-overview.png)

### 2. Financial KPI Cards

![Financial KPIs](projects/finsight-ai/docs/screenshots/financial-kpis.png)

### 3. Monthly Trends

![Monthly Trends](projects/finsight-ai/docs/screenshots/monthly-trends.png)

### 4. Data Quality

![Data Quality](projects/finsight-ai/docs/screenshots/data-quality.png)

### 5. Anomaly Detection

![Anomaly Detection](projects/finsight-ai/docs/screenshots/anomaly-detection.png)

### 6. Anomaly Analysis

![Anomaly Graphs](projects/finsight-ai/docs/screenshots/anomaly-graphs.png)

### 7. Anomaly Score Distribution

![Anomaly Score Distribution](projects/finsight-ai/docs/screenshots/anomaly-score-distribution.png)

### 8. Explainable AI

![Explainable AI](projects/finsight-ai/docs/screenshots/explainability-overview.png)

### 9. SHAP Analysis

![SHAP Analysis](projects/finsight-ai/docs/screenshots/shap-analysis.png)
## Key Features

- **Financial Analytics:** Interactive dashboards for transaction trends and financial KPIs.
- **Data Engineering:** Python-based transaction generation, ingestion and DuckDB storage.
- **dbt Analytics:** SQL transformation models for customer analytics, channel analytics and daily financial KPIs.
- **Anomaly Detection:** Machine learning model to identify unusual transaction patterns.
- **Explainable AI:** SHAP-based explanations to help interpret model predictions.
- **Data Quality:** Validation checks for missing values, duplicate transaction IDs and invalid transaction amounts.
- **Transaction Explorer:** Explore and analyse transaction records.
- **Local GenAI Assistant:** An Ollama-powered assistant with retrieval-augmented generation (RAG), available in the local environment.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Processing | Pandas, NumPy |
| Database | DuckDB |
| Data Transformation | dbt, dbt-duckdb |
| Machine Learning | Scikit-learn, Joblib |
| Explainable AI | SHAP |
| Visualisation | Streamlit, Plotly |
| Testing | Pytest |
| Local GenAI | Ollama, ChromaDB |

## Architecture

```text
Synthetic Transaction Data
          |
          v
Python Data Ingestion
          |
          v
DuckDB Database
          |
          v
dbt SQL Transformations
          |
          v
Financial Analytics
          |
          +-------------------+
          |                   |
          v                   v
  Anomaly Detection     SHAP Explainability
          |                   |
          +---------+---------+
                    |
                    v
           Streamlit Dashboard
                    |
                    v
              Live Demo
```

## dbt Analytics Models

The project includes three SQL transformation models:

- `channel_analytics.sql`
- `customer_analytics.sql`
- `daily_financial_kpis.sql`

## Testing and Data Quality

Automated tests are organised into four modules:

- `test_anomaly_model.py`
- `test_api.py`
- `test_data_validation.py`
- `test_transaction_context.py`

Run the test suite with:

```bash
pytest -v
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Chaitanyalalam17/chaitanya-portfolio.git
cd chaitanya-portfolio/projects/finsight-ai
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the data and analytics pipeline

```bash
python prepare_deployment.py
```

### 5. Launch the dashboard

```bash
streamlit run app/dashboard/cloud_dashboard.py
```

Open the local URL displayed in your terminal.

## Cloud Deployment

The Streamlit dashboard is deployed using Streamlit Community Cloud.

The cloud version supports the financial analytics and machine learning dashboard. The Ollama-powered GenAI assistant is designed for local execution and is not available in the cloud deployment.

## Data Disclaimer

This project uses synthetic transaction data for demonstration, development and testing purposes. Anomaly detection results indicate unusual patterns and should not be interpreted as confirmed fraudulent activity or financial advice.

## Future Improvements

- Expand automated testing and CI/CD workflows.
- Improve model monitoring and evaluation.
- Add further financial analytics and reporting capabilities.
- Explore secure integration with external financial data sources.

## Author

**Chaitanya Lalam**

MSc Data Science & Artificial Intelligence

GitHub: [Chaitanyalalam17](https://github.com/Chaitanyalalam17)

---

*Built as a practical portfolio project demonstrating data engineering, analytics, machine learning, explainable AI and application deployment.*
