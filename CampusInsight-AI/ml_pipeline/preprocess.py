import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import Config

def load_and_preprocess():
    """Load raw data and apply preprocessing transformations."""
    df = pd.read_csv(Config.DATA_RAW)
    
    # Drop name column (not a feature)
    df = df.drop(columns=['name'], errors='ignore')
    
    # Encode binary categoricals
    df['part_time_job_enc'] = (df['part_time_job'] == 'Yes').astype(int)
    df['extracurricular_enc'] = (df['extracurricular'] == 'Yes').astype(int)
    df['internship_enc'] = (df['internship'] == 'Yes').astype(int)
    df['placed_enc'] = (df['placed'] == 'Yes').astype(int)
    df['gender_enc'] = (df['gender'] == 'Male').astype(int)
    
    # Encode department
    dept_map = {'CSE': 0, 'ECE': 1, 'ME': 2, 'IT': 3, 'Civil': 4}
    df['department_enc'] = df['department'].map(dept_map).fillna(0).astype(int)
    
    # Encode dropout risk
    risk_map = {'Low': 0, 'Medium': 1, 'High': 2, 'Critical': 3}
    df['dropout_risk_enc'] = df['dropout_risk'].map(risk_map)
    
    # Feature engineering
    df['cgpa_improvement'] = df['current_cgpa'] - df['previous_cgpa']
    df['engagement_score'] = (df['extracurricular_enc'] * 2 + 
                               df['library_visits_per_month'] / 5 +
                               df['assignments_completed'] / 25).round(2)
    df['financial_stress'] = ((df['distance_from_college'] > 20).astype(int) + 
                               df['part_time_job_enc'] + 
                               (df['family_income'] < 500000).astype(int))
    
    # Save processed data
    os.makedirs(os.path.dirname(Config.DATA_PROCESSED), exist_ok=True)
    df.to_csv(Config.DATA_PROCESSED, index=False)
    print(f"✅ Preprocessed {len(df)} students → {Config.DATA_PROCESSED}")
    return df

def get_processed_data():
    """Load processed data, reprocessing if needed."""
    try:
        if os.path.exists(Config.DATA_PROCESSED):
            return pd.read_csv(Config.DATA_PROCESSED)
        return load_and_preprocess()
    except:
        return load_and_preprocess()

if __name__ == '__main__':
    df = load_and_preprocess()
    print(df[['student_id', 'dropout_risk', 'dropout_risk_enc', 'placed_enc']].head(10))
