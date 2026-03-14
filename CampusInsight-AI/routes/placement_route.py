from flask import Blueprint, request, jsonify, render_template
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import load_model, predict_with_features, placement_readiness
from config.config import Config

placement_bp = Blueprint('placement', __name__)

DEPT_MAP = {'CSE': 0, 'ECE': 1, 'ME': 2, 'IT': 3, 'Civil': 4}

@placement_bp.route('/placement')
def placement_page():
    return render_template('placement.html')

@placement_bp.route('/predict/placement', methods=['POST'])
def predict_placement():
    try:
        data = request.get_json()
        artifact = load_model(Config.PLACEMENT_MODEL)

        dept_str = data.get('department', 'CSE')
        dept_enc = DEPT_MAP.get(dept_str, 0)

        input_dict = {
            'current_cgpa':             float(data.get('current_cgpa', 7.5)),
            'attendance_percentage':    float(data.get('attendance_percentage', 80)),
            'internship_enc':           int(data.get('internship', 0)),
            'backlogs':                 int(data.get('backlogs', 0)),
            'extracurricular_enc':      int(data.get('extracurricular', 0)),
            'study_hours_per_day':      float(data.get('study_hours_per_day', 5)),
            'mental_health_score':      float(data.get('mental_health_score', 7)),
            'library_visits_per_month': float(data.get('library_visits_per_month', 5)),
            'assignments_completed':    float(data.get('assignments_completed', 80)),
            'placement_score':          float(data.get('placement_score', 70)),
            'department_enc':           dept_enc,
            'semester':                 int(data.get('semester', 6)),
        }

        pred, probas = predict_with_features(artifact, input_dict, Config.PLACEMENT_FEATURES)
        placement_prob = round(float(probas[1]) * 100, 1) if probas and len(probas) > 1 else (100.0 if pred == 1 else 0.0)
        readiness, read_color = placement_readiness(placement_prob / 100)

        tips = []
        if input_dict['current_cgpa'] < 7.5:
            tips.append("🎓 Target CGPA ≥ 7.5 — clears most company shortlist filters")
        if not input_dict['internship_enc']:
            tips.append("💼 Complete at least one internship — it's the #1 placement differentiator")
        if input_dict['placement_score'] < 75:
            tips.append("🧩 Practice aptitude & DSA daily — target 75+ on mock tests")
        if input_dict['backlogs'] > 0:
            tips.append(f"📚 Clear {int(input_dict['backlogs'])} pending backlog(s) before campus recruitment")
        if not input_dict['extracurricular_enc']:
            tips.append("🏆 Build portfolio via hackathons, open-source, or technical events")
        if input_dict['attendance_percentage'] < 75:
            tips.append("📅 Improve attendance to ≥75% — required for placement eligibility")
        if not tips:
            tips.append("🌟 Outstanding profile! Focus on mock interviews and company research")

        return jsonify({
            'success': True,
            'placement_prediction': 'Yes' if pred == 1 else 'No',
            'placement_probability': placement_prob,
            'readiness': readiness,
            'readiness_color': read_color,
            'tips': tips
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
