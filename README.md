# 🎓 DropoutAI — Student Dropout Prediction System

> **AI-powered early warning system to identify at-risk students before it's too late.**  
> Powered by **Crypto AI** &nbsp;·&nbsp; Developed by **Mohana Krishnan**

---

## 📌 Overview

**DropoutAI** is a full-stack machine learning web application that predicts whether a student is at risk of dropping out based on academic, demographic, and socioeconomic factors. It uses three trained ML models — **Logistic Regression**, **Random Forest**, and **XGBoost** — and automatically selects the best-performing one for predictions.

The system includes:
- 🔐 User **Login / Register** with session management  
- 🤖 Real-time **AI prediction** with risk scoring  
- 📊 **SHAP-based** key factor explanations  
- 🕓 Per-user **prediction history** with student names  
- 📈 Interactive **model insight charts**  
- 🏫 IIT crisis data dashboard backed by real RTI disclosures  

---

## 🖼️ Features at a Glance

| Feature | Description |
|---|---|
| 🎯 Dropout Prediction | Instant risk scoring with probability distribution |
| 👤 Student Name Tracking | Each prediction stores the student's name in history |
| 📊 Risk Levels | Low / Medium / High classification with visual meter |
| 🔍 Key Factors | Top 5 influencing features via Random Forest importance |
| 🕓 History Sidebar | Per-user prediction log with timestamps |
| 📉 Model Insights | 7 chart types (ROC-AUC, SHAP, Confusion Matrix, etc.) |
| 🏫 IIT Crisis Data | Real dropout statistics from India's top institutions |
| 📱 Responsive Design | Fully mobile-friendly dark UI with animations |

---

## 🛠️ Tech Stack

### Backend
- **Python 3.10+**
- **Flask** — Web framework & routing
- **Scikit-learn** — Logistic Regression, Random Forest, StandardScaler
- **XGBoost** — Gradient boosted tree model
- **imbalanced-learn (SMOTE)** — Class balancing
- **SHAP** — Model explainability
- **Joblib** — Model serialisation
- **Pandas / NumPy** — Data processing

### Frontend
- **HTML5 / Vanilla CSS / JavaScript** (no frameworks)
- **Font Awesome 6** — Icons
- **Google Fonts (Inter)** — Typography
- Scroll-reveal animations, parallax orbs, glassmorphism cards

### Storage
- `users.json` — File-based user store (hashed passwords)
- `history.json` — Per-user prediction history (last 50 entries)

---

## 📁 Project Structure

```
drop out prediction data/
│
├── app_new.py                  # Flask application (routes, auth, prediction API)
├── train_new_model.py          # Model training script (LR, RF, XGBoost + SHAP)
├── create_new_dataset.py       # Synthetic dataset generator
├── new_dataset.csv             # Training dataset (~3,000 student records)
├── requirements.txt            # Python dependencies
├── users.json                  # Registered user accounts (auto-created)
├── history.json                # Prediction history (auto-created)
│
├── models/                     # Saved ML artefacts
│   ├── best_model.pkl          # Best performing model (auto-selected)
│   ├── random_forest.pkl       # Random Forest (used for feature importance)
│   ├── scaler.pkl              # StandardScaler
│   ├── label_encoder.pkl       # Class label encoder
│   ├── feature_names.pkl       # Ordered feature list
│   └── metrics.json            # Accuracy, F1, ROC-AUC, CV scores
│
├── static/
│   ├── style_new.css           # Full UI stylesheet (dark theme, animations)
│   ├── script_new.js           # Frontend logic (prediction, history, charts)
│   └── plots/                  # Pre-generated visualisation PNGs
│       ├── class_distribution.png
│       ├── model_comparison.png
│       ├── confusion_matrices.png
│       ├── roc_auc_curves.png
│       ├── feature_importance.png
│       ├── shap_summary.png
│       └── correlation_heatmap.png
│
└── templates/
    ├── index.html              # Main dashboard (hero, predict, insights, about)
    └── login.html              # Login / Register page
```

---

## ⚙️ Input Features

The model accepts **9 features** per student:

| Feature | Type | Range / Values |
|---|---|---|
| **Student Name** | Text | Any name (stored in history only) |
| **Current GPA** | Float | 0.0 – 10.0 |
| **Previous Grade** | Float | 0.0 – 10.0 |
| **Attendance Rate** | Integer | 0 – 100 % |
| **Age at Enrollment** | Integer | 15 – 60 |
| **Gender** | Radio | Female (0) / Male (1) |
| **Family Education** | Radio | No (0) / Yes (1) |
| **Single Parent** | Radio | No (0) / Yes (1) |
| **Financial Status** | Radio | Bad (0) / Moderate (1) / Good (2) |
| **Discipline Level** | Radio | Bad (0) / Moderate (1) / Good (2) |

> ℹ️ `student_name` is stored in history for identification but **not** passed to the ML model.

---

## 🚀 Getting Started

### 1. Clone / Download the Project

```bash
cd "drop out prediction data"
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate the Dataset *(if needed)*

```bash
python create_new_dataset.py
```

### 4. Train the Models *(if needed)*

```bash
python train_new_model.py
```

This will:
- Train Logistic Regression, Random Forest, and XGBoost
- Apply SMOTE for class balancing
- Run 5-fold cross-validation
- Select the best model automatically
- Save all artefacts to `models/`
- Generate all chart images to `static/plots/`

### 5. Run the Flask App

```bash
python app_new.py
```

Open your browser and navigate to:

```
http://localhost:5000
```

---

## 🔐 Authentication

- **Register** a new account on the login page
- Passwords are hashed using **SHA-256** before storage
- Sessions are maintained server-side via Flask's `session`
- Each user has their own isolated prediction history

---

## 📊 Model Performance

Three models are evaluated and compared:

| Model | Primary Metric | Notes |
|---|---|---|
| Logistic Regression | Accuracy + F1 | Baseline linear model |
| Random Forest | Accuracy + F1 + ROC-AUC | Used for feature importance |
| XGBoost | Accuracy + F1 + ROC-AUC | Often best performer |

The **best model** (highest F1-score) is automatically saved as `best_model.pkl` and used for all predictions shown on the dashboard.

---

## 🧠 How Predictions Work

```
Student Data (9 features)
        │
        ▼
StandardScaler.transform()
        │
        ▼
best_model.predict() + predict_proba()
        │
        ├──► Predicted Class  (Dropout / Graduate)
        ├──► Dropout Probability  (0–100%)
        ├──► Risk Level  (Low / Medium / High)
        └──► Top 5 Factors  (RF feature importance × input values)
```

**Risk thresholds:**
- 🟢 **Low** — Dropout probability < 40%
- 🟡 **Medium** — 40% ≤ probability < 65%
- 🔴 **High** — Probability ≥ 65%

---

## 🗃️ API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Main dashboard (login required) |
| `GET` | `/login` | Login / Register page |
| `POST` | `/auth/login` | Authenticate user (JSON) |
| `POST` | `/auth/register` | Register new user (JSON) |
| `GET` | `/auth/logout` | Clear session & redirect |
| `POST` | `/predict` | Run dropout prediction (JSON) |
| `GET` | `/history` | Get current user's prediction history |
| `POST` | `/history/clear` | Clear current user's prediction history |
| `GET` | `/api/metrics` | Get model metrics JSON |

---

## 🌐 Data Sources

The IIT crisis statistics displayed on the dashboard are sourced from:

- Ministry of Education responses to RTI queries (2019–2023)
- Parliamentary Standing Committee on Education Report on Student Welfare in IITs (2022)
- Annual Report disclosures — Ministry of Education, Government of India

---

## 📦 Requirements

```
flask
pandas
numpy
scikit-learn
imbalanced-learn
xgboost
shap
matplotlib
seaborn
joblib
```

Install all at once:

```bash
pip install -r requirements.txt
```

---

## 👨‍💻 Developer

**Mohana Krishnan**  
⚡ Powered by **Crypto AI**

---

## 📄 License

This project is built for **educational and research purposes**. Dataset is synthetic and does not contain any real student PII.

---

*DropoutAI — Helping institutions identify at-risk students early and save academic careers through the power of machine learning.*
