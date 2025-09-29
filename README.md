# 🛡️ BAF-Fraud-Detection

A complete end-to-end Machine Learning system for fraud detection using the **BAF Suite base dataset**. This project covers everything from data preprocessing, model training, MLflow tracking, to API deployment using FastAPI and a custom-built frontend — all wrapped in Docker.

---

## 🚀 Project Objective

Fraudulent financial activity detection is a high-stakes problem where catching the bad actors early can save millions. However, minimizing **False Positives** is equally important to avoid customer dissatisfaction. In this project:

- We target a **Recall-oriented** detection strategy.
- Specifically optimize for a **False Positive Rate (FPR) under 5%**, making it viable for real-world deployment.

---

## 📊 Dataset: [BAF Suite Base Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1)

This dataset simulates mobile money transactions and includes labeled fraud cases. Features include customer behavior, transaction types, time of day, device info, and more.

---

## 📌 Feature Breakdown

| Feature                       | Description |
|------------------------------|-------------|
| `income`                     | Monthly income of the user |
| `name_email_similarity`      | Cosine similarity between the user's name and email |
| `prev_address_months_count`  | Duration at the previous address |
| `current_address_months_count` | Duration at the current address |
| `customer_age`               | Age of the user |
| `days_since_request`         | Time since application was made |
| `intended_balcon_amount`     | Amount requested |
| `zip_count_4w`               | Zip code reuse count in last 4 weeks |
| `velocity_6h`, `24h`, `4w`   | Transaction velocities over time |
| `device_distinct_emails_8w`  | Email count from same device |
| `device_fraud_count`         | Number of past frauds from this device |
| `month`                      | Month of the request |
| `credit_risk_score`          | Risk score computed from past data |
| `foreign_request`            | Whether the request was made outside the country |
| `payment_type`, `employment_status`, `housing_status`, `source`, `device_os` | Categorical features encoded during training |

---

## 🧠 ML Pipeline Overview

- 📦 **Preprocessing**: Null imputation, encoding categorical features using `get_dummies`, no scaling (tree-based model)
- 🌳 **Model**: XGBoostClassifier
- 📈 **Tracking**: MLflow experiment logging + model registry
- 🧪 **Evaluation**: Cross-validation with SMOTE balancing
- 🧪 **Target Metric**: `recall_score`, with FPR threshold enforcement

---

## 🧪 Experimentation Highlights

- Achieved **~0.78 recall** using XGBoost with class balancing
- Maintained FPR below 5% via careful threshold tuning
- Hyperparameter tuning via GridSearchCV

---

## 🌐 Web Interface

- ⚙️ **Backend**: FastAPI REST endpoint with pydantic validation
- 💻 **Frontend**: HTML + CSS + JS form for user inputs with 2 modes:
    - Dictionary input
    - Individual field inputs

---

## 🐳 Dockerized Architecture

- Runs the frontend and backend in a single container
- Built and tested using:

```bash
docker build -t fraud-detect-app .
docker run -p 8000:8000 fraud-detect-app
```


## 📁 Project Structure

```
fraud_detection_mlops/
│
├── backend/
│   ├── inference.py           # FastAPI backend with ML model loading
│   ├── expected_columns.json  # Ensures input consistency
│   └── xgb_model/             # Saved XGBoost model
│
├── frontend/
│   ├── index.html             # Web UI
│   ├── style.css              # Styling
│   └── script.js              # Prediction logic
│
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Getting Started Locally

```bash
git clone https://github.com/Raghavgali/BAF-Fraud-Detection.git
cd BAF-Fraud-Detection
docker build -t fraud-detect-app .
docker run -p 8000:8000 fraud-detect-app
```

Open your browser and navigate to: `http://localhost:8000`

---

## ✨ Future Enhancements

- ✅ Airflow DAG for retraining
- ✅ Model monitoring and alerting
- ✅ Switch to cloud deployment 
- ✅ Frontend improvements and form validations

---

