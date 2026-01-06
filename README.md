# 🔮 ClearSight ML

**Automated, Interpretable Machine Learning for Non-Technical Users.**

ClearSight ML is an end-to-end data science system designed to bridge the gap between complex ML algorithms and business decision-makers. It automatically ingests data, detects risks, selects the most *interpretable* model for the job, and translates mathematical outputs into plain-English business insights.

---

## 🚀 Features

*   **🚫 Black-Box Free:** We strictly refuse "black box" models. Every prediction is backed by transparent logic using **Explainable Boosting Machines (EBM)**, **Logistic Regression**, or **Prophet**.
*   **🗣️ Plain Language Translator:** Automatically converts coefficients (e.g., `beta = 0.5`) into human sentences (e.g., *"Increasing Ad Spend strongly increases Sales"*).
*   **🩺 Data Health Check:** Scans your data for "silent killers" like missing values, ID columns, or target imbalance, and explains them in non-technical terms.
*   **🧠 Auto-Decision Engine:** Automatically detects if you need **Classification** (Yes/No), **Regression** (Numbers), or **Time-Series Forecasting** based on your data.
*   **🖥️ Dual Interface:**
    *   **Streamlit Dashboard:** For interactive, no-code analysis.
    *   **FastAPI Backend:** For integrating these insights into other apps.

---

## 📦 Installation

Prerequisites: Python 3.8+

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/clearsight-ml.git
    cd clearsight-ml
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

---

## 💻 Usage

### Option 1: The Interactive Dashboard (Recommended)
This launches a browser-based tool where you can upload CSVs and get reports.
```bash
streamlit run ui/app.py
```

### Option 2: The API
This starts a high-performance REST API for programmatic access.
```bash
python api/main.py
```
*   **API Docs:** Visit `http://localhost:8000/docs` to test endpoints.
*   **Endpoint:** POST `/analyze` with a JSON payload of your dataset.

---

## 📊 Data Requirements

ClearSight ML is designed for **structured tabular data** (CSVs, Excel).

*   **Supported Types:** Numerical, Categorical, Boolean, and Dates.
*   **Ingestion:** Automatically handles encoding issues (Latin1/UTF-8) and date parsing.
*   **Limitations:** Does not support images, audio, or unstructured text (NLP) in this MVP version.

---

## 🏗️ Model Architecture

The system uses a **Decision Engine** to dynamically select the best tool:

| Task | Primary Model | Alternative | Why? |
| :--- | :--- | :--- | :--- |
| **Classification** | **Explainable Boosting Classifier (EBM)** | Logistic Regression | EBMs offer state-of-the-art accuracy while remaining additive (fully interpretable). |
| **Regression** | **Explainable Boosting Regressor (EBM)** | Linear Regression | Handles non-linear trends (e.g., risk peaking at middle age) transparently. |
| **Time Series** | **Prophet** | (None) | Handles business cycles, holidays, and missing data robustly. |

**Why EBM?**
Developed by Microsoft Research, EBMs are "glass-box" models. They learn a separate graph for each feature, allowing us to visualize exactly how `Age` or `Price` impacts the prediction, unlike Random Forests or Neural Networks which hide this logic.

---

## ⚙️ Training Pipeline

1.  **Ingestion & Validation:** Data is loaded and checked for "garbage in" (empty files, single columns).
2.  **Preprocessing:**
    *   Dates are exploded into `Year`, `Month`, `DayOfWeek` to capture seasonal trends.
    *   Missing values are imputed (Median for numbers, "Unknown" for categories).
    *   Categorical variables are One-Hot Encoded.
3.  **Training:** The selected model is trained on 80% of the data.
4.  **Evaluation:**
    *   **Classification:** Accuracy & AUC.
    *   **Regression:** MAE & R².
    *   **Translation:** Metrics are converted to plain English (e.g., "Correctness Rate").

---

## 🚀 Deployment

The project is modularized for easy deployment:
*   **`clearsight/`**: Core Python package (can be installed via pip).
*   **`ui/`**: Standalone Streamlit app (deployable to Streamlit Cloud).
*   **`api/`**: Standalone FastAPI app (deployable to Docker/Kubernetes).

To deploy the API with Docker (conceptual):
```dockerfile
FROM python:3.9-slim
COPY . /app
RUN pip install -r requirements.txt
CMD ["python", "api/main.py"]
```

---

## 🔮 Future Work

*   **Global What-If Analysis:** Interactive sliders in the UI to simulate business scenarios.
*   **PDF Export:** Generate a downloadable PDF version of the Markdown report.
*   **Advanced Time Series:** Support for external regressors in Prophet (e.g., "Does weather affect my Sales forecast?").
*   **Outlier Removal:** Automated (optional) cleaning of extreme outliers identified in the Profiling stage.
