"""
=============================================================================
 Student Dropout Prediction System — Flask App (New Simplified Features)
=============================================================================
  Features: current_gpa, previous_grade, attendance_rate,
            family_education, single_parent, financial_status,
            age_at_enrollment, gender, discipline_level
  Extras  : Login/Register, Prediction History per user
=============================================================================
"""
from flask import (Flask, render_template, request, jsonify,
                   session, redirect, url_for, flash)
import numpy as np
import pandas as pd
import joblib, json, os, hashlib, uuid
from datetime import datetime
from functools import wraps

app = Flask(__name__)
app.secret_key = "dropout_ai_secret_2024_xK9@"

# ── Load ML artifacts ────────────────────────────────────────────────────────
MODEL_DIR     = "models"
best_model    = joblib.load(f"{MODEL_DIR}/best_model.pkl")
scaler        = joblib.load(f"{MODEL_DIR}/scaler.pkl")
label_encoder = joblib.load(f"{MODEL_DIR}/label_encoder.pkl")
rf_model      = joblib.load(f"{MODEL_DIR}/random_forest.pkl")
feature_names = joblib.load(f"{MODEL_DIR}/feature_names.pkl")

with open(f"{MODEL_DIR}/metrics.json") as f:
    metrics = json.load(f)

CLASS_NAMES  = metrics['class_names']
TOP_FEATURES = metrics['top_features']
BEST_NAME    = metrics['best_model']

# ── Simple file-based user store ────────────────────────────────────────────
USERS_FILE   = "users.json"
HISTORY_FILE = "history.json"

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE) as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            return json.load(f)
    return {}

def save_history(hist):
    with open(HISTORY_FILE, "w") as f:
        json.dump(hist, f, indent=2)

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

# ── Risk helper ──────────────────────────────────────────────────────────────
def get_risk(dropout_prob):
    if dropout_prob >= 0.65:   return "High",   "#e74c3c"
    elif dropout_prob >= 0.40: return "Medium",  "#f39c12"
    else:                      return "Low",     "#2ecc71"

# ── Auth decorator ───────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login_page'))
        return f(*args, **kwargs)
    return decorated

# ── ROUTES ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if 'user' not in session:
        return redirect(url_for('login_page'))
    return render_template("index.html",
                           metrics=metrics,
                           best_name=BEST_NAME,
                           top_features=TOP_FEATURES,
                           username=session['user'])

@app.route("/login", methods=["GET"])
def login_page():
    if 'user' in session:
        return redirect(url_for('index'))
    return render_template("login.html")

@app.route("/auth/login", methods=["POST"])
def auth_login():
    data  = request.get_json()
    users = load_users()
    uname = data.get("username", "").strip().lower()
    pw    = data.get("password", "")
    if uname in users and users[uname]["password"] == hash_pw(pw):
        session['user'] = uname
        return jsonify({"status": "ok"})
    return jsonify({"status": "error", "message": "Invalid username or password"}), 401

@app.route("/auth/register", methods=["POST"])
def auth_register():
    data  = request.get_json()
    users = load_users()
    uname = data.get("username", "").strip().lower()
    pw    = data.get("password", "")
    if not uname or not pw:
        return jsonify({"status": "error", "message": "Username and password required"}), 400
    if len(uname) < 3:
        return jsonify({"status": "error", "message": "Username must be at least 3 characters"}), 400
    if len(pw) < 6:
        return jsonify({"status": "error", "message": "Password must be at least 6 characters"}), 400
    if uname in users:
        return jsonify({"status": "error", "message": "Username already taken"}), 409
    users[uname] = {"password": hash_pw(pw), "created": datetime.now().isoformat()}
    save_users(users)
    session['user'] = uname
    return jsonify({"status": "ok"})

@app.route("/auth/logout")
def auth_logout():
    session.clear()
    return redirect(url_for('login_page'))

@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        data   = request.get_json()
        # Extract only the ML features (exclude non-feature fields like student_name)
        values = [float(data.get(f, 0)) for f in feature_names]
        X      = np.array(values).reshape(1, -1)
        X_sc   = scaler.transform(X)

        pred_idx   = best_model.predict(X_sc)[0]
        proba      = best_model.predict_proba(X_sc)[0]
        pred_label = CLASS_NAMES[pred_idx]

        dropout_idx  = CLASS_NAMES.index("Dropout")
        dropout_prob = float(proba[dropout_idx])
        risk_label, risk_color = get_risk(dropout_prob)

        # Feature importance via RF
        rf_imp       = rf_model.feature_importances_
        feat_contribs = {feature_names[i]: float(rf_imp[i] * values[i])
                         for i in range(len(feature_names))}
        top_factors = sorted(feat_contribs.items(),
                             key=lambda x: abs(x[1]), reverse=True)[:5]

        result = {
            "status":        "success",
            "prediction":    pred_label,
            "probabilities": {cls: round(float(p) * 100, 2)
                              for cls, p in zip(CLASS_NAMES, proba)},
            "dropout_prob":  round(dropout_prob * 100, 2),
            "risk_level":    risk_label,
            "risk_color":    risk_color,
            "top_factors":   [{"feature": k, "score": round(v, 4)}
                               for k, v in top_factors]
        }

        # Save to history
        hist = load_history()
        user = session['user']
        if user not in hist:
            hist[user] = []
        hist[user].insert(0, {
            "id":         str(uuid.uuid4())[:8],
            "timestamp":  datetime.now().strftime("%d %b %Y, %I:%M %p"),
            "inputs":     data,
            "result":     {k: v for k, v in result.items() if k != "status"}
        })
        # Keep only last 50 per user
        hist[user] = hist[user][:50]
        save_history(hist)

        return jsonify(result)

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route("/history")
@login_required
def history():
    hist = load_history()
    user_hist = hist.get(session['user'], [])
    return jsonify({"status": "ok", "history": user_hist})

@app.route("/history/clear", methods=["POST"])
@login_required
def clear_history():
    hist = load_history()
    hist[session['user']] = []
    save_history(hist)
    return jsonify({"status": "ok"})

@app.route("/api/metrics")
def api_metrics():
    return jsonify(metrics)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
