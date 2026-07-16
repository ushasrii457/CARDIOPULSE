from flask import Flask, request, jsonify, session, send_file, render_template
from flask_cors import CORS
import pickle, numpy as np, io, os
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from datetime import datetime
from reportlab.lib import colors
from flask_mail import Mail, Message


app = Flask(
    __name__,
    template_folder="templates",
    static_folder="../static"
)
app.secret_key = "secret"
app.config.update(
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False
)
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = 'cardiopulse000@gmail.com'
app.config['MAIL_PASSWORD'] = 'jivu kqnq ndkk zobi'
app.config['MAIL_DEFAULT_SENDER'] = 'cardiopulse000@gmail.com'

mail = Mail(app)

CORS(app, supports_credentials=True)

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///cardiopulse.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# ======================= MODELS =======================

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))
    is_admin = db.Column(db.Boolean, default=False)

class ActivityLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    action = db.Column(db.String(100))
    risk_level = db.Column(db.String(50), nullable=True) 
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

class Appointment(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    hospital_name = db.Column(db.String(200))
    patient_name = db.Column(db.String(200))
    phone = db.Column(db.String(20))
    email = db.Column(db.String(200))
    department = db.Column(db.String(100))
    date = db.Column(db.String(50))
    time = db.Column(db.String(50))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# ======================= ML MODELS =======================

# ======================= ML MODELS =======================

model = None
scaler = None

try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    print("✅ Model Loaded:", type(model))   # 👈 ADD THIS LINE

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    print("✅ Model and scaler loaded successfully")

except Exception as e:
    print("❌ Model loading failed:", e)

# ======================= ROUTES =======================

@app.route("/predict", methods=["POST"])
def predict():
    print("Predict route called")

    if "user_id" not in session:
        print("User not logged in")
        return jsonify({"error": "Login required"}), 401

    try:
        d = request.get_json()
        print("Received data:", d)

        features = [
            float(d['age']),
            float(d['gender']),
            float(d['chest_pain']),
            float(d['rest_bp']),
            float(d['cholesterol']),
            float(d['sugar']),
            float(d['ecg']),
            float(d['max_hr']),
            float(d['exang']),
            float(d['oldpeak']),
            float(d['slope']),
            float(d['vessels']),
            float(d['thal'])
        ]

        features = np.array([features])

        scaled = scaler.transform(features)

        prob = model.predict_proba(scaled)[0][1] * 100
        print("Prediction:", prob)

        # Risk classification
        if prob > 70:
            risk_level = "High Risk"
            color = "#dc2626"

        elif prob > 40:
            risk_level = "Moderate Risk"
            color = "#f59e0b"

        else:
            risk_level = "Low Risk"
            color = "#16a34a"

        log = ActivityLog(action="prediction", risk_level=risk_level)
        db.session.add(log)
        db.session.commit()

        return jsonify({
            "patient_name": d.get('patient_name', "Unknown"),
            "probability": round(prob, 2),
            "risk_level": risk_level,
            "color": color
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)}), 500


@app.route("/download_report", methods=["POST"])
def report():
    data = request.get_json()

    patient = data.get("patient_name")
    probability = data.get("probability")
    risk = data.get("risk_level")

    # optional: inputs sent from frontend
    inputs = {
    "Age": data.get("age"),
    "Gender": data.get("gender"),
    "Chest Pain Type": data.get("chest_pain"),
    "Resting Blood Pressure": data.get("rest_bp"),
    "Cholesterol": data.get("cholesterol"),
    "Fasting Blood Sugar": data.get("sugar"),
    "Rest ECG": data.get("ecg"),
    "Max Heart Rate": data.get("max_hr"),
    "Exercise Angina": data.get("exang"),
    "Oldpeak": data.get("oldpeak"),
    "Slope": data.get("slope"),
    "Major Vessels": data.get("vessels"),
    "Thalassemia": data.get("thal")
}

    # save activity
    log = ActivityLog(action="report_download", risk_level=risk)
    db.session.add(log)
    db.session.commit()

    buf = io.BytesIO()
    p = canvas.Canvas(buf, pagesize=letter)

    width, height = letter

    # ===== WATERMARK =====
    p.setFont("Helvetica-Bold", 80)
    p.setFillColorRGB(0.9,0.9,0.9)
    p.saveState()
    p.translate(width/2, height/2)
    p.rotate(45)
    p.drawCentredString(0,0,"CARDIOPULSE")
    p.restoreState()

    # ===== HEADER BAR =====
    p.setFillColorRGB(0.1,0.3,0.6)
    p.rect(0, height-90, width, 90, fill=1)

    p.setFillColorRGB(1,1,1)
    p.setFont("Helvetica-Bold", 24)
    p.drawCentredString(width/2, height-50, "CARDIOPULSE DIAGNOSTIC REPORT")

    p.setFont("Helvetica", 10)
    p.drawRightString(width-40, height-70,
        datetime.now().strftime("%d %B %Y  %H:%M"))

    # ===== PATIENT SECTION =====
    p.setFillColorRGB(0,0,0)
    p.setFont("Helvetica-Bold", 16)
    p.drawString(60, height-130, f"Patient Name: {patient}")

    p.setFont("Helvetica", 12)
    p.drawString(60, height-150, f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    # ===== INPUT PARAMETERS =====
    p.setFont("Helvetica-Bold", 14)
    p.drawString(60, height-190, "Health Parameters")

    p.setFont("Helvetica", 11)

    y = height - 220

    for key, value in inputs.items():
        p.drawString(80, y, f"{key} : {value}")
        y -= 18

    # ===== PREDICTION SECTION =====
    p.setFont("Helvetica-Bold", 14)
    p.drawString(60, y-10, "Prediction Result")

    p.setFont("Helvetica", 12)
    p.drawString(80, y-35, f"Heart Disease Probability : {probability}%")

    # ===== RISK COLOR =====
    if risk == "High Risk":
        color = (1,0.3,0.3)
    elif risk == "Moderate Risk":
        color = (1,0.7,0.2)
    else:
        color = (0.3,0.8,0.4)

    # ===== RISK BOX =====
    p.setFillColorRGB(*color)
    p.rect(60, y-80, width-120, 40, fill=1)

    p.setFillColorRGB(1,1,1)
    p.setFont("Helvetica-Bold", 16)
    p.drawCentredString(width/2, y-60, f"Heart Disease Risk Level: {risk}")

    # ===== RECOMMENDATION =====
    suggestions = {
        "High Risk":"High probability detected. Immediate consultation with a cardiologist is recommended.",
        "Medium Risk":"Moderate risk detected. Maintain healthy lifestyle and schedule medical checkups.",
        "Low Risk":"Low risk detected. Continue balanced diet and regular exercise."
    }

    p.setFillColorRGB(0,0,0)
    p.setFont("Helvetica-Bold", 14)
    p.drawString(60, y-120, "Medical Recommendation")

    p.setFont("Helvetica", 11)

    text = p.beginText(60, y-140)
    text.textLines(suggestions.get(risk,"Consult a doctor for medical advice."))
    p.drawText(text)

    # ===== DISCLAIMER =====
    p.setFont("Helvetica-Oblique", 10)
    p.setFillColorRGB(0.4,0.4,0.4)

    p.drawCentredString(
        width/2,
        80,
        "This report is generated using Machine Learning algorithms."
    )

    p.drawCentredString(
        width/2,
        65,
        "This is not a medical diagnosis. Please consult a qualified doctor."
    )

    # ===== FOOTER =====
    p.setFont("Helvetica-Oblique", 9)
    p.drawCentredString(width/2, 40, "Generated by CardioPulse ML System")

    p.showPage()
    p.save()

    buf.seek(0)

    return send_file(buf, as_attachment=True, download_name="CardioPulse_Report.pdf")
# ======================= ADMIN ROUTE =======================

@app.route("/admin_stats", methods=["GET"])
def get_admin_stats():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    user = User.query.get(session["user_id"])
    if not user or not user.is_admin:
        return jsonify({"error": "Admin access required"}), 403

    return jsonify({
        "total_users": User.query.count(),
        "total_predictions": ActivityLog.query.filter_by(action="prediction").count(),
        "total_reports": ActivityLog.query.filter_by(action="report_download").count(),
        "total_appointments": Appointment.query.count(),   # ⭐ ADD THIS
        "risk_counts": {
            "High": ActivityLog.query.filter_by(risk_level="High Risk").count(),
            "Moderate": ActivityLog.query.filter_by(risk_level="Moderate Risk").count(),
            "Low": ActivityLog.query.filter_by(risk_level="Low Risk").count()
        }
    })

# ======================= AUTH ROUTES =======================

@app.route("/signup", methods=["POST"])
def signup():
    data = request.get_json()
    if User.query.filter_by(username=data["username"]).first():
        return jsonify({"error": "Exists"}), 400
    user = User(username=data["username"], password=generate_password_hash(data["password"]))
    db.session.add(user)
    db.session.commit()
    return jsonify({"message": "Success"}), 201

@app.route("/login", methods=["POST"])
def login():
    data = request.get_json()
    user = User.query.filter_by(username=data["username"]).first()
    if user and check_password_hash(user.password, data["password"]):
        session["user_id"] = user.id
        session["username"] = user.username
        return jsonify({"is_admin": user.is_admin, "username": user.username}), 200
    return jsonify({"error": "Invalid"}), 401

@app.route("/logout", methods=["GET"])
def logout():
    session.clear()
    return jsonify({"success": True})

# ✅ UPDATED ROUTE (ONLY CHANGE)
@app.route("/check_auth", methods=["GET"])
def check_auth():
    if "user_id" in session:
        user = User.query.get(session["user_id"])
        return jsonify({
            "isLoggedIn": True,
            "is_admin": user.is_admin,
            "username": user.username
        })
    return jsonify({"isLoggedIn": False})

# ======================= ADMIN AUTO-CREATION =======================

def setup_admin():
    with app.app_context():
        db.create_all()
        try:
            admin = User.query.filter_by(username="cardioadmin").first()
            if not admin:
                admin_pw = generate_password_hash("admin123")
                new_admin = User(username="cardioadmin", password=admin_pw, is_admin=True)
                db.session.add(new_admin)
                db.session.commit()
                print("--- SUCCESS: Admin account 'cardioadmin' created. ---")
            else:
                print("--- INFO: Admin already exists. ---")
        except Exception as e:
            print(f"--- ERROR: Database structure is still outdated. ---")
            print(f"Details: {e}")
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/prediction")
def prediction_page():
    if "user_id" not in session:
        return redirect("/")   # or login page
    return render_template("prediction.html")


# -------- ADD THESE ROUTES BELOW --------

@app.route("/heart-info")
def heart_info():
    return render_template("heart-info.html")

@app.route("/symptoms")
def symptoms():
    return render_template("symptoms.html")

@app.route("/know-before-you-start")
def know():
    return render_template("know-before-you-start.html")

@app.route("/risk-categories")
def risk_categories():
    return render_template("risk-categories.html")

@app.route("/tips")
def tips():
    return render_template("tips.html")

@app.route("/trusted-doctors")
def doctors():
    return render_template("trusted-doctors.html")

@app.route("/trusted-hospitals")
def hospitals():
    return render_template("trusted-hospitals.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/purpose")
def purpose():
    return render_template("purpose.html")

@app.route("/learn-more")
def learn():
    return render_template("learn-more.html")
@app.route("/<page>")
def open_page(page):
    return render_template(f"{page}.html")
@app.route("/admin")
def admin_page():
    return render_template("admin.html")
@app.route("/book-appointment", methods=["POST"])
def book_appointment():

    hospital = request.form.get("hospital_name")
    patient = request.form.get("patient_name")
    phone = request.form.get("phone")
    email = request.form.get("email")
    department = request.form.get("department")
    date = request.form.get("date")
    time = request.form.get("time")

    appointment = Appointment(
        hospital_name=hospital,
        patient_name=patient,
        phone=phone,
        email=email,
        department=department,
        date=date,
        time=time
    )

    db.session.add(appointment)
    db.session.commit()

    # send email notification
    msg = Message(
        subject="New CardioPulse Appointment",
        recipients=["cardiopulse000@gmail.com"]
    )

    msg.body = f"""
New Appointment Booked

Hospital: {hospital}
Patient: {patient}
Phone: {phone}
Email: {email}
Department: {department}
Date: {date}
Time: {time}
"""

    mail.send(msg)

    return jsonify({"message": "Appointment booked successfully"})

if __name__ == "__main__":
    setup_admin()
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False, threaded=True)