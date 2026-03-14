"""
CampusInsight AI — Main Flask Application
==========================================
Runs on http://localhost:5000
Auto-trains ML models on first launch if models are missing.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, render_template
from config.config import Config
from utils.metrics import get_dashboard_stats
from routes.attendance_route import attendance_bp
from routes.dropout_route import dropout_bp
from routes.placement_route import placement_bp

app = Flask(__name__)
app.config.from_object(Config)

# ── Register blueprints ──────────────────────────
app.register_blueprint(attendance_bp)
app.register_blueprint(dropout_bp)
app.register_blueprint(placement_bp)

# ── Dashboard ────────────────────────────────────
@app.route('/')
def dashboard():
    stats = get_dashboard_stats()
    return render_template('index.html', stats=stats)

# ── Bootstrap models ─────────────────────────────
def ensure_models():
    """Train all models if any .pkl file is missing."""
    models_needed = [Config.ATTENDANCE_MODEL, Config.DROPOUT_MODEL, Config.PLACEMENT_MODEL]
    if any(not os.path.exists(m) for m in models_needed):
        print("⚙️  Training ML models (first run)…")
        from ml_pipeline.train_attendance import train as t1
        from ml_pipeline.train_dropout import train as t2
        from ml_pipeline.train_placement import train as t3
        t1(); t2(); t3()
        print("✅ All models ready!")

if __name__ == '__main__':
    os.makedirs(Config.MODELS_DIR, exist_ok=True)
    ensure_models()
    app.run(debug=True, host='0.0.0.0', port=5000)
