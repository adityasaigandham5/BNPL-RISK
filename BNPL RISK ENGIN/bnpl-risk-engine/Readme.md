# BNPL-RISK
### Buy Now, Pay Later – Intelligent Credit Risk Scoring & Prediction Engine

An end-to-end Machine Learning project designed to evaluate Buy Now, Pay Later (BNPL) credit risk, estimate default probability, and support data-driven lending decisions.

---

## Project Overview

BNPL-RISK is a credit risk assessment platform that uses machine learning and statistical credit scoring techniques to analyze customer creditworthiness.

The project aims to help financial institutions and BNPL providers identify potentially high-risk customers, improve lending decisions, and manage credit default exposure.

## Key Features

- Credit Risk Assessment
- Default Probability Prediction
- XGBoost Classification
- Logistic Regression
- Weight of Evidence (WoE)
- Information Value (IV)
- PDO-Based Credit Scorecard
- FastAPI Prediction API
- Streamlit Interactive Dashboard

*Verify each feature against the actual implementation before publishing.*

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Feature Engineering | WoE, IV |
| Model Explainability | SHAP (if implemented) |
| Backend | FastAPI |
| Frontend | Streamlit |
| Visualization | Matplotlib, Seaborn |
| Development | Jupyter Notebook, Git |

## System Architecture

```text
Customer / Credit Data
        |
        v
Data Preprocessing
        |
        v
Feature Engineering
        |
        v
WoE / IV Analysis
        |
        v
Machine Learning Models
        |
        +---- XGBoost
        |
        +---- Logistic Regression
        |
        v
Credit Risk Prediction
        |
        v
PDO Credit Scorecard
        |
        v
FastAPI / Streamlit
        |
        v
Risk Assessment Dashboard
```

## Machine Learning Methodology

### 1. Data Preprocessing
- Data cleaning
- Missing value handling
- Outlier analysis
- Feature preparation

### 2. Feature Engineering
- Weight of Evidence transformation
- Information Value calculation
- Risk-based feature selection

### 3. Model Development
- Logistic Regression
- XGBoost Classification

### 4. Credit Scoring
- Probability of default estimation
- PDO-based scorecard (if implemented)
- Customer risk categorization

### 5. Model Evaluation

Metrics to document after running the model:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

## Project Structure

```text
BNPL-RISK/
│
├── BNPL RISK ENGIN/
│   ├── data/
│   ├── notebooks/
│   ├── src/
│   ├── models/
│   ├── app/
│   └── [other project files]
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Update this structure to match the actual repository.*

## Installation & Setup

### 1. Clone Repository

```bash
git clone https://github.com/adityasaigandham5/BNPL-RISK.git
cd BNPL-RISK
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Application

**Streamlit:**

```bash
streamlit run <actual_streamlit_file.py>
```

**FastAPI:**

```bash
uvicorn <actual_module>:<actual_app_variable> --reload
```

Replace the placeholders with the actual entry points in the repository.

## Live Demo

- Streamlit Dashboard: [Coming Soon]
- FastAPI Documentation: [Coming Soon]
- GitHub Repository: https://github.com/adityasaigandham5/BNPL-RISK

## Screenshots

Add actual application screenshots here after running the project.

## Model Performance

| Metric | Result |
|---|---|
| Accuracy | To be evaluated |
| Precision | To be evaluated |
| Recall | To be evaluated |
| F1 Score | To be evaluated |
| ROC-AUC | To be evaluated |

## Business Applications

- BNPL customer credit assessment
- Lending risk analysis
- Default probability estimation
- Credit portfolio monitoring
- Risk-based lending decisions

## Author

**Gandham Adityasai**

GitHub: https://github.com/adityasaigandham5

## Disclaimer

This project is developed for educational, research, and portfolio demonstration purposes. Predictions are not intended to replace regulated credit underwriting or professional financial risk assessment.

---
