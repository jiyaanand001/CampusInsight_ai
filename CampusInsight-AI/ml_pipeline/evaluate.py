import pickle, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, r2_score, mean_absolute_error,
                             classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split
from config.config import Config
from ml_pipeline.preprocess import get_processed_data

def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def evaluate_all():
    df = get_processed_data()
    results = {}
    
    # ── Attendance ──────────────────────────────
    try:
        art = load_pkl(Config.ATTENDANCE_MODEL)
        model = art['model']
        X = df[Config.ATTENDANCE_FEATURES]
        y = df['attendance_percentage']
        _, X_t, _, y_t = train_test_split(X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE)
        p = model.predict(X_t)
        results['attendance'] = {
            'R2': round(r2_score(y_t, p), 4),
            'MAE': round(mean_absolute_error(y_t, p), 2),
            'status': '✅ Good' if r2_score(y_t, p) > 0.8 else '⚠️ Needs tuning'
        }
        print(f"Attendance — R²:{results['attendance']['R2']} MAE:{results['attendance']['MAE']}")
    except Exception as e:
        results['attendance'] = {'error': str(e)}

    # ── Dropout ─────────────────────────────────
    try:
        drt = load_pkl(Config.DROPOUT_MODEL)
        model = drt['model']
        X = df[Config.DROPOUT_FEATURES]
        y = df['dropout_risk_enc']
        _, X_t, _, y_t = train_test_split(X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE, stratify=y)
        p = model.predict(X_t)
        acc = accuracy_score(y_t, p)
        results['dropout'] = {
            'accuracy': round(acc, 4),
            'report': classification_report(y_t, p, target_names=['Low','Medium','High','Critical'], zero_division=0),
            'status': '✅ Good' if acc > 0.8 else '⚠️ Needs tuning'
        }
        print(f"Dropout — Accuracy:{results['dropout']['accuracy']}")
    except Exception as e:
        results['dropout'] = {'error': str(e)}

    # ── Placement ───────────────────────────────
    try:
        plt_ = load_pkl(Config.PLACEMENT_MODEL)
        model = plt_['model']
        X = df[Config.PLACEMENT_FEATURES]
        y = df['placed_enc']
        _, X_t, _, y_t = train_test_split(X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE)
        p = model.predict(X_t)
        acc = accuracy_score(y_t, p)
        results['placement'] = {
            'accuracy': round(acc, 4),
            'report': classification_report(y_t, p, target_names=['Not Placed','Placed'], zero_division=0),
            'status': '✅ Good' if acc > 0.8 else '⚠️ Needs tuning'
        }
        print(f"Placement — Accuracy:{results['placement']['accuracy']}")
    except Exception as e:
        results['placement'] = {'error': str(e)}

    return results

if __name__ == '__main__':
    results = evaluate_all()
    print("\n══ Full Evaluation Report ══")
    for k, v in results.items():
        print(f"\n[{k.upper()}]")
        for metric, val in v.items():
            if metric != 'report':
                print(f"  {metric}: {val}")
