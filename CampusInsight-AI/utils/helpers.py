import pickle
import pandas as pd
import numpy as np
from config.config import Config

_model_cache = {}

def load_model(path):
    """Load a model from pkl file with caching."""
    if path not in _model_cache:
        with open(path, 'rb') as f:
            _model_cache[path] = pickle.load(f)
    return _model_cache[path]

def predict_with_features(artifact, input_dict, feature_list):
    """Create a DataFrame for prediction to preserve feature names."""
    model = artifact['model']
    row = {f: input_dict.get(f, 0) for f in feature_list}
    X = pd.DataFrame([row])
    pred = model.predict(X)[0]
    proba = None
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X)[0].tolist()
    return pred, proba

def get_risk_label(code):
    return Config.DROPOUT_RISK_MAP.get(int(code), 'Unknown')

def get_risk_color(label):
    return {'Low': '#22c55e', 'Medium': '#f59e0b', 'High': '#ef4444', 'Critical': '#a855f7'}.get(label, '#64748b')

def attendance_status(pct):
    if pct >= 90: return 'Excellent', '#22c55e'
    if pct >= 75: return 'Good', '#3b82f6'
    if pct >= 60: return 'Average', '#f59e0b'
    return 'Poor', '#ef4444'

def placement_readiness(prob):
    if prob >= 0.8: return 'Highly Ready', '#22c55e'
    if prob >= 0.6: return 'Ready', '#3b82f6'
    if prob >= 0.4: return 'Needs Preparation', '#f59e0b'
    return 'Requires Significant Work', '#ef4444'
