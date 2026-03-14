import pandas as pd
import numpy as np
import pickle, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from config.config import Config
from ml_pipeline.preprocess import get_processed_data

def train():
    df = get_processed_data()
    
    features = Config.DROPOUT_FEATURES
    X = df[features]
    y = df['dropout_risk_enc']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE, stratify=y
    )
    
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=2,
            class_weight='balanced',
            random_state=Config.RANDOM_STATE
        ))
    ])
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X, y, cv=min(Config.CV_FOLDS, len(y)//4), scoring='accuracy')
    
    print(f"📊 Dropout Model — Accuracy: {acc:.4f} | CV: {cv_scores.mean():.4f}±{cv_scores.std():.4f}")
    
    # Feature importances
    fi = dict(zip(features, model.named_steps['rf'].feature_importances_))
    top_features = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]
    print(f"   Top Features: {top_features}")
    
    os.makedirs(Config.MODELS_DIR, exist_ok=True)
    with open(Config.DROPOUT_MODEL, 'wb') as f:
        pickle.dump({'model': model, 'features': features, 'accuracy': acc, 'feature_importances': fi}, f)
    print(f"✅ Saved → {Config.DROPOUT_MODEL}")
    return model

if __name__ == '__main__':
    train()
