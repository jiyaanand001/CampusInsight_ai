from flask import Blueprint, request, jsonify, render_template
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import load_model, predict_with_features, get_risk_label, get_risk_color
from config.config import Config

dropout_bp = Blueprint('dropout', __name__)

INTERVENTIONS = {
    'Low':      ["✅ Maintain current academic pace", "🎯 Explore internship & research opportunities", "📈 Set long-term career goals with mentor"],
    'Medium':   ["📅 Schedule monthly advisor check-ins", "👥 Join peer study groups immediately", "💰 Explore scholarship options for financial relief", "⚖️ Reduce part-time work hours if possible"],
    'High':     ["🚨 Immediate academic counselor meeting required", "📝 Enroll in academic support / tutoring program", "💬 Family counseling session recommended", "🏦 Apply for emergency financial aid"],
    'Critical': ["🆘 Emergency intervention — contact coordinator NOW", "🏥 Personal counseling session this week", "📞 Notify parent / guardian immediately", "📋 Consider medical/personal leave of absence", "🤝 Assign dedicated student buddy/mentor"]
}

@dropout_bp.route('/dropout')
def dropout_page():
    return render_template('dropout.html')

@dropout_bp.route('/predict/dropout', methods=['POST'])
def predict_dropout():
    try:
        data = request.get_json()
        artifact = load_model(Config.DROPOUT_MODEL)

        input_dict = {
            'attendance_percentage':    float(data.get('attendance_percentage', 75)),
            'current_cgpa':             float(data.get('current_cgpa', 7.0)),
            'backlogs':                 int(data.get('backlogs', 0)),
            'part_time_job_enc':        int(data.get('part_time_job', 0)),
            'mental_health_score':      float(data.get('mental_health_score', 7)),
            'family_income':            float(data.get('family_income', 600000)),
            'distance_from_college':    float(data.get('distance_from_college', 10)),
            'assignments_completed':    float(data.get('assignments_completed', 80)),
            'study_hours_per_day':      float(data.get('study_hours_per_day', 5)),
            'extracurricular_enc':      int(data.get('extracurricular', 0)),
            'semester':                 int(data.get('semester', 4)),
            'library_visits_per_month': float(data.get('library_visits_per_month', 5)),
        }

        pred_code, probas = predict_with_features(artifact, input_dict, Config.DROPOUT_FEATURES)
        risk_label = get_risk_label(pred_code)
        risk_color = get_risk_color(risk_label)

        risk_probabilities = {}
        risk_order = ['Low', 'Medium', 'High', 'Critical']
        if probas and len(probas) >= 4:
            for i, label in enumerate(risk_order):
                risk_probabilities[label] = round(probas[i] * 100, 1)
        else:
            risk_probabilities = {k: 0.0 for k in risk_order}

        return jsonify({
            'success': True,
            'risk_level': risk_label,
            'risk_code': int(pred_code),
            'risk_color': risk_color,
            'probabilities': risk_probabilities,
            'interventions': INTERVENTIONS.get(risk_label, [])
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
