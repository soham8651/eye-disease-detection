from flask import Flask, request, render_template, redirect, url_for, send_from_directory
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import json
from werkzeug.utils import secure_filename
from fpdf import FPDF
from datetime import datetime
from collections import Counter
from dateutil import parser  # pip install python-dateutil

# Configuration
UPLOAD_FOLDER = 'uploads'
REPORT_FOLDER = 'static/reports'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model
model = load_model('vgg19_eye_model2.h5')

# Class label mapping
class_labels = {
    0: "Cataract",
    1: "Diabetic Retinopathy",
    2: "Glaucoma",
    3: "Normal"
}

class_info = {
    "Cataract": {
        "symptoms": [
            "Blurry or cloudy vision",
            "Difficulty seeing at night",
            "Sensitivity to light and glare",
            "Seeing halos around lights",
            "Fading or yellowing of colors"
        ],
        "precautions": [
            "Regular eye check-ups",
            "Wear sunglasses to reduce UV exposure",
            "Avoid smoking and excessive alcohol",
            "Maintain a healthy diet rich in vitamins",
            "Surgery is effective in advanced cases"
        ]
    },
    "Diabetic Retinopathy": {
        "symptoms": [
            "Floaters or dark spots in vision",
            "Blurred vision",
            "Impaired color vision",
            "Dark or empty areas in vision",
            "Vision loss"
        ],
        "precautions": [
            "Control blood sugar levels",
            "Manage blood pressure and cholesterol",
            "Regular eye exams for early detection",
            "Avoid smoking",
            "Laser surgery or injections in severe cases"
        ]
    },
    "Glaucoma": {
        "symptoms": [
            "Loss of peripheral vision",
            "Tunnel vision in advanced stages",
            "Eye pain and redness",
            "Nausea or vomiting with severe eye pain",
            "Halos around lights"
        ],
        "precautions": [
            "Regular eye pressure monitoring",
            "Use prescribed eye drops regularly",
            "Avoid excessive caffeine",
            "Protect eyes from injury",
            "Surgery may be required in some cases"
        ]
    },
    "Normal": {
        "symptoms": [
            "No signs of disease detected"
        ],
        "precautions": [
            "Maintain regular eye exams",
            "Protect eyes from UV exposure",
            "Healthy diet and lifestyle"
        ]
    }
}

IMG_SIZE = (224, 224)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(filepath):
    img = image.load_img(filepath, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

def generate_pdf(predicted_label, image_path, symptoms, precautions, confidence, username="User"):
    pdf = FPDF()
    pdf.add_page()

    # Title
    pdf.set_font("Arial", 'B', 18)
    pdf.set_text_color(46, 49, 146)
    pdf.cell(0, 10, " Vision Guard - Retina Disease Report", ln=True, align="C")

    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", '', 12)
    pdf.ln(8)

    now = datetime.now()
    date_str = now.strftime("%B %d, %Y")
    time_str = now.strftime("%I:%M %p")

    pdf.cell(0, 8, f"Date: {date_str}", ln=True)
    pdf.cell(0, 8, f"Time: {time_str}", ln=True)
    pdf.ln(10)

    # Disease Heading
    pdf.set_font("Arial", 'BU', 13)
    pdf.set_text_color(220, 50, 50)
    pdf.cell(0, 10, f"Detected Disease: {predicted_label} ({round(confidence , 2)}% )", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(6)

    start_y = pdf.get_y()
    text_x = 10
    image_x = 130

    # Symptoms
    pdf.set_xy(text_x, start_y)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "Symptoms:", ln=True)
    pdf.set_font("Arial", '', 12)

    for s in symptoms:
        pdf.set_x(text_x)
        pdf.cell(0, 8, f"- {s}", ln=True)

    precautions_start_y = pdf.get_y()

    # Retina Image
    if os.path.exists(image_path):
        pdf.set_xy(image_x, start_y)
        pdf.set_font("Arial", 'I', 11)
        pdf.cell(0, 8, "Retina Scan Image:", ln=True)
        pdf.image(image_path, x=image_x, y=start_y + 8, w=60)
    else:
        pdf.set_xy(image_x, start_y)
        pdf.set_font("Arial", 'I', 11)
        pdf.set_text_color(200, 0, 0)
        pdf.cell(0, 8, "Image not found!", ln=True)
        pdf.set_text_color(0, 0, 0)

    pdf.set_y(max(precautions_start_y, start_y + 70))

    # Precautions
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "How to Control or Reduce:", ln=True)
    pdf.set_font("Arial", '', 12)

    for p in precautions:
        pdf.cell(0, 8, f"- {p}", ln=True)

    pdf.ln(18)
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 8, "Doctor's Signature: ___________________________", ln=True)

    filename = f"{predicted_label}{now.strftime('%Y%m%d%H%M%S')}.pdf"
    report_path = os.path.join(REPORT_FOLDER, filename)
    pdf.output(report_path)

    return filename

@app.route('/login.html')
def login():
    return send_from_directory('templates', 'login.html')

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/reports/<filename>')
def report_file(filename):
    return send_from_directory(REPORT_FOLDER, filename)

@app.route('/analytics')
def analytics():
    logs_path = "static/data/logs.json"
    if not os.path.exists(logs_path):
        return render_template('analytics.html', chart_data={})

    with open(logs_path, "r") as f:
        logs = json.load(f)

    # Filter only current month logs
    current_month = datetime.now().month
    this_month_logs = [l for l in logs if parser.parse(l["timestamp"]).month == current_month]

    # Count classes
    class_counts = dict(Counter([l["class"] for l in this_month_logs]))

    return render_template('analytics.html', chart_data=class_counts)

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        file = request.files.get('file')
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            img = preprocess_image(filepath)
            prediction = model.predict(img)[0]
            predicted_class_index = np.argmax(prediction)
            confidence = float(prediction[predicted_class_index]) * 100

            CONFIDENCE_THRESHOLD = 85.0
            if confidence < CONFIDENCE_THRESHOLD:
                return render_template('invalid.html', message="Uploaded image does not appear to be a valid retinal scan. Please try again with a proper retinal image.")

            predicted_label = class_labels.get(predicted_class_index, "Unknown")

            info = class_info.get(predicted_label, {})
            symptoms = info.get("symptoms", [])
            precautions = info.get("precautions", [])

            # ✅ LOGGING PREDICTION
            log_entry = {
                "class": predicted_label,
                "confidence": round(confidence, 2),
                "timestamp": datetime.now().isoformat()
            }

            logs_path = "static/data/logs.json"
            os.makedirs(os.path.dirname(logs_path), exist_ok=True)

            if os.path.exists(logs_path):
                with open(logs_path, "r") as f:
                    logs = json.load(f)
            else:
                logs = []

            logs.append(log_entry)

            with open(logs_path, "w") as f:
                json.dump(logs, f, indent=2)

            # PDF & result
            pdf_filename = generate_pdf(predicted_label, filepath, symptoms, precautions, confidence)

            return render_template(
                'result.html',
                prediction=predicted_class_index,
                class_name=predicted_label,
                confidence=round(confidence, 2),
                symptoms=symptoms,
                precautions=precautions,
                image_filename=filename,
                pdf_filename=pdf_filename
            )

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
 