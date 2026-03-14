import pandas as pd
import numpy as np
import pickle, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from config.config import Config
from ml_pipeline.preprocess import get_processed_data

def train():
    df = get_processed_data()
    
    features = Config.ATTENDANCE_FEATURES
    X = df[features]
    y = df['attendance_percentage']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE
    )
    
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('gbr', GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            subsample=0.8,
            random_state=Config.RANDOM_STATE
        ))
    ])
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=Config.CV_FOLDS, scoring='r2')
    
    print(f"📊 Attendance Model — R²: {r2:.4f} | MAE: {mae:.2f} | CV R²: {cv_scores.mean():.4f}±{cv_scores.std():.4f}")
    
    os.makedirs(Config.MODELS_DIR, exist_ok=True)
    with open(Config.ATTENDANCE_MODEL, 'wb') as f:
        pickle.dump({'model': model, 'features': features, 'r2': r2, 'mae': mae}, f)
    print(f"✅ Saved → {Config.ATTENDANCE_MODEL}")
    return model

if __name__ == '__main__':
    train()
