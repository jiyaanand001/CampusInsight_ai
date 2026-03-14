from flask import Blueprint, request, jsonify, render_template
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import load_model, predict_with_features, attendance_status
from config.config import Config

attendance_bp = Blueprint('attendance', __name__)

@attendance_bp.route('/attendance')
def attendance_page():
    return render_template('attendance.html')

@attendance_bp.route('/predict/attendance', methods=['POST'])
def predict_attendance():
    try:
        data = request.get_json()
        artifact = load_model(Config.ATTENDANCE_MODEL)

        input_dict = {
            'study_hours_per_day':      float(data.get('study_hours_per_day', 5)),
            'assignments_completed':    float(data.get('assignments_completed', 80)),
            'previous_cgpa':            float(data.get('previous_cgpa', 7.0)),
            'mental_health_score':      float(data.get('mental_health_score', 7)),
            'extracurricular_enc':      int(data.get('extracurricular', 0)),
            'library_visits_per_month': float(data.get('library_visits_per_month', 5)),
            'part_time_job_enc':        int(data.get('part_time_job', 0)),
            'distance_from_college':    float(data.get('distance_from_college', 10)),
            'family_income':            float(data.get('family_income', 600000)),
            'semester':                 int(data.get('semester', 4)),
        }

        pred, _ = predict_with_features(artifact, input_dict, Config.ATTENDANCE_FEATURES)
        pred = float(max(0, min(100, pred)))
        status, color = attendance_status(pred)

        recommendations = []
        if input_dict['study_hours_per_day'] < 4:
            recommendations.append("📚 Increase daily study hours — aim for 4–6 hours minimum")
        if input_dict['mental_health_score'] < 6:
            recommendations.append("🧠 Seek counseling support — mental health directly impacts attendance")
        if input_dict['part_time_job_enc'] == 1:
            recommendations.append("⏰ Balance work schedule carefully — consider weekend shifts only")
        if input_dict['distance_from_college'] > 20:
            recommendations.append("🏠 Consider hostel accommodation to reduce commute fatigue")
        if input_dict['extracurricular_enc'] == 0:
            recommendations.append("🎭 Join one club or society — engagement boosts attendance motivation")
        if input_dict['library_visits_per_month'] < 3:
            recommendations.append("📖 Visit library regularly — self-study spaces improve discipline")
        if not recommendations:
            recommendations.append("🌟 Excellent habits! Maintain this consistency through semester end")

        return jsonify({
            'success': True,
            'predicted_attendance': round(pred, 1),
            'status': status,
            'status_color': color,
            'recommendations': recommendations
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
