import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import Config

def get_dashboard_stats():
    """Compute live stats from processed (or raw) data."""
    try:
        path = Config.DATA_PROCESSED if os.path.exists(Config.DATA_PROCESSED) else Config.DATA_RAW
        df = pd.read_csv(path)
    except Exception as e:
        return {'error': str(e), 'total_students': 0}

    total = len(df)
    placed_col = 'placed_enc' if 'placed_enc' in df.columns else 'placed'
    if placed_col == 'placed':
        placed = (df['placed'] == 'Yes').sum()
    else:
        placed = int(df['placed_enc'].sum())

    avg_att = round(float(df['attendance_percentage'].mean()), 1)
    avg_cgpa = round(float(df['current_cgpa'].mean()), 2)

    risk_col = 'dropout_risk'
    risk_dist = df[risk_col].value_counts().to_dict() if risk_col in df.columns else {}

    dept_dist = df['department'].value_counts().to_dict() if 'department' in df.columns else {}

    critical_students = []
    if 'dropout_risk' in df.columns:
        crit = df[df['dropout_risk'].isin(['High', 'Critical'])].copy()
        name_col = 'student_id'
        for _, row in crit.head(5).iterrows():
            critical_students.append({
                'id': row.get('student_id', 'N/A'),
                'risk': row.get('dropout_risk', 'N/A'),
                'attendance': row.get('attendance_percentage', 0),
                'cgpa': row.get('current_cgpa', 0)
            })

    # Gender split
    gender_dist = {}
    if 'gender' in df.columns:
        gender_dist = df['gender'].value_counts().to_dict()

    # Avg mental health per dept
    mental_dept = {}
    if 'mental_health_score' in df.columns and 'department' in df.columns:
        mental_dept = df.groupby('department')['mental_health_score'].mean().round(1).to_dict()

    return {
        'total_students': int(total),
        'placed_students': int(placed),
        'placement_rate': round(placed / total * 100, 1) if total else 0,
        'avg_attendance': avg_att,
        'avg_cgpa': avg_cgpa,
        'risk_distribution': risk_dist,
        'dept_distribution': dept_dist,
        'critical_students': critical_students,
        'gender_distribution': gender_dist,
        'mental_health_by_dept': mental_dept,
    }
