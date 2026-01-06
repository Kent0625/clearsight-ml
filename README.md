# ClearSight ML

**Version:** 0.1.0-alpha  
**License:** MIT  
**Python:** 3.8+

## Project Overview

ClearSight ML is an automated machine learning (AutoML) system designed to prioritize **model interpretability** over opaque performance metrics. Unlike traditional AutoML frameworks that optimize purely for accuracy using "black-box" ensembles, ClearSight ML restricts its search space to "white-box" architectures—specifically Generalized Additive Models (GAMs) and linear baselines.

The system provides an end-to-end pipeline that ingests raw tabular data, performs heuristic quality assurance, selects the appropriate statistical task (Classification, Regression, or Time-Series Forecasting), and generates natural language explanations for model predictions. It is architected as a modular Python library exposing both a Streamlit-based graphical interface and a RESTful API via FastAPI.

## Key Features

*   **Strict Interpretability Constraints:** Utilizes Explainable Boosting Machines (EBMs), Logistic Regression, and Prophet. Rejects opaque architectures (e.g., Neural Networks, Random Forests) to ensure full decision transparency.
*   **Automated Task Detection:** dynamic inference of statistical tasks (Classification vs. Regression vs. Forecasting) based on target variable cardinality and data type analysis.
*   **Natural Language Generation (NLG):** Algorithmic translation of model coefficients, log-odds, and additive terms into business-centric textual insights.
*   **Automated Data Profiling:** Heuristic detection of data quality issues, including sparsity, high cardinality, target imbalance, and stationarity violations.
*   **Dual Deployment Architecture:**
    *   **Interactive UI:** Streamlit dashboard for rapid prototyping and business user interaction.
    *   **Headless API:** FastAPI backend for integration into microservices architectures.

## System Architecture

The project follows a modular design pattern with strict separation of concerns:

1.  **Ingestion Layer (`clearsight.ingestion`):** Robust CSV parsing with automated encoding detection (UTF-8, Latin1) and datetime schema inference.
2.  **Profiling Engine (`clearsight.profiling`):** Statistical analysis module that generates a `DataProfile` object, flagging technical risks prior to modeling.
3.  **Decision Engine (`clearsight.decision_engine`):** Rule-based logic for model selection. Prioritizes EBMs for non-linear tabular data and Prophet for temporal data.
4.  **Training Module (`clearsight.trainer`):** Standardization wrapper for Scikit-Learn, InterpretML, and Prophet estimators. Handles imputation and categorical encoding.
5.  **Explanation Engine (`clearsight.explainer`):** Post-hoc analysis module extracting global feature importance and local prediction contributions.

## Installation

### Prerequisites

*   Python 3.8 or higher
*   pip package manager

### Setup

1.  Clone the repository:
    ```bash
    git clone https://github.com/Kent0625/clearsight-ml.git
    cd clearsight-ml
    ```

2.  Create and activate a virtual environment (recommended):
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # Linux/Mac
    source venv/bin/activate
    ```

3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Graphical User Interface (Streamlit)

The web-based dashboard allows users to upload datasets and generate reports interactively.

```bash
streamlit run ui/app.py
```

Access the dashboard at `http://localhost:8501`.

### REST API (FastAPI)

The stateless API enables programmatic analysis.

```bash
python api/main.py
```

*   **Base URL:** `http://localhost:8000`
*   **Documentation:** `http://localhost:8000/docs` (Swagger UI)

#### Example Endpoint: `/analyze`

**Method:** `POST`  
**Payload:**
```json
{
  "data": [{"age": 25, "income": 50000, "churn": 0}, ...],
  "target_column": "churn"
}
```

## Methodology

### Model Selection Strategy

The Decision Engine selects models based on the following hierarchy:

| Task Type | Primary Model | Alternative Model | Rationale |
| :--- | :--- | :--- | :--- |
| **Classification** | Explainable Boosting Classifier (EBM) | Logistic Regression | EBMs capture non-linearities and pairwise interactions while maintaining additivity, offering accuracy comparable to XGBoost with full interpretability. |
| **Regression** | Explainable Boosting Regressor (EBM) | Linear Regression | Allows for the modeling of complex continuous functions without sacrificing the ability to inspect individual feature contribution functions. |
| **Time Series** | Facebook Prophet | N/A | Decomposes time series into trend, seasonality, and holidays, providing intuitive parameters for business forecasting. |

### Evaluation Metrics

*   **Classification:** Accuracy, Area Under ROC Curve (AUC).
*   **Regression:** Mean Absolute Error (MAE), R-Squared ($R^2$).
*   **Time Series:** Mean Absolute Error (MAE) on validation split.

## Future Roadmap

*   **Global Sensitivity Analysis:** Implementation of interactive partial dependence plots (PDP) within the UI.
*   **Report Export:** Latex/PDF generation for formalized reporting.
*   **Advanced Time Series:** Support for external regressors in Prophet models.
*   **CI/CD Integration:** Automated testing pipelines for data validation.

## Contributing

Contributions are welcome. Please adhere to the following guidelines:

1.  Fork the repository.
2.  Create a feature branch (`git checkout -b feature/NewFeature`).
3.  Ensure code adheres to PEP 8 standards.
4.  Submit a Pull Request with a detailed description of changes.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.