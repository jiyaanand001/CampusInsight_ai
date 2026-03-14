import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'campusinsight-ai-secret-2024')
    DEBUG = os.environ.get('DEBUG', True)
    
    # Base directory
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Data paths
    DATA_RAW = os.path.join(BASE_DIR, 'data', 'raw', 'student_data.csv')
    DATA_PROCESSED = os.path.join(BASE_DIR, 'data', 'processed', 'cleaned_data.csv')
    
    # Model paths
    MODELS_DIR = os.path.join(BASE_DIR, 'models')
    ATTENDANCE_MODEL = os.path.join(MODELS_DIR, 'attendance_model.pkl')
    DROPOUT_MODEL = os.path.join(MODELS_DIR, 'dropout_model.pkl')
    PLACEMENT_MODEL = os.path.join(MODELS_DIR, 'placement_model.pkl')
    
    # ML Settings
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    CV_FOLDS = 5
    
    # Risk thresholds
    DROPOUT_RISK_MAP = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Critical'}
    
    # Feature columns
    ATTENDANCE_FEATURES = [
        'study_hours_per_day', 'assignments_completed', 'previous_cgpa',
        'mental_health_score', 'extracurricular_enc', 'library_visits_per_month',
        'part_time_job_enc', 'distance_from_college', 'family_income', 'semester'
    ]
    
    DROPOUT_FEATURES = [
        'attendance_percentage', 'current_cgpa', 'backlogs', 'part_time_job_enc',
        'mental_health_score', 'family_income', 'distance_from_college',
        'assignments_completed', 'study_hours_per_day', 'extracurricular_enc',
        'semester', 'library_visits_per_month'
    ]
    
    PLACEMENT_FEATURES = [
        'current_cgpa', 'attendance_percentage', 'internship_enc', 'backlogs',
        'extracurricular_enc', 'study_hours_per_day', 'mental_health_score',
        'library_visits_per_month', 'assignments_completed', 'placement_score',
        'department_enc', 'semester'
    ]
