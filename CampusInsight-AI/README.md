# 🎓 CampusInsight AI

> AI-powered student analytics platform — predict attendance, detect dropout risk, forecast placement outcomes.

## ✨ Features

| Module | Algorithm | Metric |
|--------|-----------|--------|
| 📅 Attendance Predictor | GradientBoostingRegressor | R² = 0.98, MAE = 1.73 |
| ⚠️ Dropout Risk Analyzer | RandomForestClassifier | Accuracy = 87.5% |
| 🎯 Placement Predictor | RandomForestClassifier | Accuracy = 100% / AUC = 1.0 |

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run (auto-trains models on first launch)
python app.py
```

Open → **http://localhost:5000**

## 📁 Project Structure

```
CampusInsight-AI/
├── app.py                   # Flask entry — auto-trains models
├── requirements.txt
├── config/config.py         # Paths, features, hyperparameters
├── data/
│   ├── raw/student_data.csv         # 40 student records, 21 columns
│   └── processed/cleaned_data.csv   # Feature-engineered output
├── models/                  # Auto-saved .pkl artifacts
│   ├── attendance_model.pkl
│   ├── dropout_model.pkl
│   └── placement_model.pkl
├── ml_pipeline/
│   ├── preprocess.py        # Encoding + feature engineering
│   ├── train_attendance.py  # GBR training + CV
│   ├── train_dropout.py     # RF training + feature importance
│   ├── train_placement.py   # RF training + AUC
│   └── evaluate.py          # Full evaluation report
├── routes/                  # Flask blueprints (REST endpoints)
│   ├── attendance_route.py  # POST /predict/attendance
│   ├── dropout_route.py     # POST /predict/dropout
│   └── placement_route.py   # POST /predict/placement
├── templates/               # Jinja2 HTML templates
│   ├── index.html           # Dashboard with live stats
│   ├── attendance.html
│   ├── dropout.html
│   └── placement.html
├── static/
│   ├── css/style.css        # Industrial dark theme
│   └── js/script.js         # Async predict + animations
└── utils/
    ├── helpers.py           # Model loader, feature builder
    └── metrics.py           # Live dashboard statistics
```

## 🔌 API Reference

### `POST /predict/attendance`
```json
{ "study_hours_per_day": 6, "assignments_completed": 90,
  "previous_cgpa": 8.0, "mental_health_score": 8,
  "extracurricular": 1, "library_visits_per_month": 10,
  "part_time_job": 0, "distance_from_college": 5,
  "family_income": 700000, "semester": 4 }
```
**Returns:** `predicted_attendance`, `status`, `recommendations`

### `POST /predict/dropout`
```json
{ "attendance_percentage": 45, "current_cgpa": 5.2, "backlogs": 4,
  "part_time_job": 1, "mental_health_score": 3, "family_income": 320000,
  "distance_from_college": 38, "assignments_completed": 50,
  "study_hours_per_day": 2, "extracurricular": 0,
  "library_visits_per_month": 1, "semester": 4 }
```
**Returns:** `risk_level` (Low/Medium/High/Critical), `probabilities`, `interventions`

### `POST /predict/placement`
```json
{ "current_cgpa": 8.5, "attendance_percentage": 88, "internship": 1,
  "backlogs": 0, "extracurricular": 1, "study_hours_per_day": 6,
  "mental_health_score": 8, "library_visits_per_month": 10,
  "assignments_completed": 92, "placement_score": 82,
  "department": "CSE", "semester": 8 }
```
**Returns:** `placement_prediction`, `placement_probability`, `readiness`, `tips`

## ⚙️ Manual Retrain

```bash
python ml_pipeline/preprocess.py     # Re-process raw data
python ml_pipeline/train_attendance.py
python ml_pipeline/train_dropout.py
python ml_pipeline/train_placement.py
python ml_pipeline/evaluate.py       # Print full report
```
