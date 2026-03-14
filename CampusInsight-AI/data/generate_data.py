import pandas as pd
import numpy as np
import os

np.random.seed(42)
n = 1000

departments = ['Computer Science', 'Electronics', 'Mechanical', 'Civil', 'Business']
genders = ['Male', 'Female', 'Other']

data = {
    'student_id': [f'STU{str(i).zfill(4)}' for i in range(1, n+1)],
    'name': [f'Student_{i}' for i in range(1, n+1)],
    'age': np.random.randint(18, 25, n),
    'gender': np.random.choice(genders, n, p=[0.55, 0.43, 0.02]),
    'department': np.random.choice(departments, n),
    'semester': np.random.randint(1, 9, n),
    'cgpa': np.round(np.random.uniform(4.0, 10.0, n), 2),
    'attendance_percentage': np.round(np.random.uniform(40, 100, n), 1),
    'assignments_completed': np.random.randint(0, 20, n),
    'backlogs': np.random.randint(0, 6, n),
    'library_visits': np.random.randint(0, 50, n),
    'extracurricular_score': np.random.randint(0, 100, n),
    'internship_done': np.random.choice([0, 1], n, p=[0.4, 0.6]),
    'projects_count': np.random.randint(0, 8, n),
    'communication_score': np.random.randint(1, 10, n),
    'technical_score': np.random.randint(1, 10, n),
    'family_income': np.random.choice(['Low', 'Medium', 'High'], n, p=[0.3, 0.5, 0.2]),
    'distance_from_college': np.random.randint(0, 100, n),
    'part_time_job': np.random.choice([0, 1], n, p=[0.7, 0.3]),
    'scholarship': np.random.choice([0, 1], n, p=[0.6, 0.4]),
}

df = pd.DataFrame(data)

# Derived targets
df['will_dropout'] = ((df['cgpa'] < 5.5) & (df['attendance_percentage'] < 60) & (df['backlogs'] > 2)).astype(int)
df['will_dropout'] = np.where(np.random.random(n) < 0.05, 1 - df['will_dropout'], df['will_dropout'])

df['placed'] = ((df['cgpa'] > 6.5) & (df['communication_score'] > 5) & (df['technical_score'] > 5) & (df['internship_done'] == 1)).astype(int)
df['placed'] = np.where(np.random.random(n) < 0.1, 1 - df['placed'], df['placed'])

os.makedirs('data/raw', exist_ok=True)
df.to_csv('data/raw/student_data.csv', index=False)
print(f"Generated {n} student records -> data/raw/student_data.csv")
