import os
import json
import numpy as np
from flask import Flask, request, render_template, session, redirect, url_for, flash
from werkzeug.utils import secure_filename
from PIL import Image
import mysql.connector
import google.generativeai as genai
import tensorflow as tf
from tensorflow.keras.models import load_model

# ===== Flask App =====
app = Flask(__name__)
app.secret_key = 'c9e1f6a8d45b40f99a7b91c9f73d26b1'

# ===== Gemini (keep or move API key to env var) =====
# Consider moving the API key to an environment variable for security.
genai.configure(api_key=os.getenv("GENAI_API_KEY", "AIzaSyD6CpJwRmQLsVMbJ4_1idyGYEy4IEP2ALY"))
gemini_model = genai.GenerativeModel("gemini-2.0-flash")

# ===== Upload folder =====
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ===== DB Connection =====
def get_db_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "gateway01.us-west-2.prod.aws.tidbcloud.com"),
        port=int(os.getenv("DB_PORT", 4000)),
        user=os.getenv("DB_USER", "4hsxebvZdCzhmGW.root"),
        password=os.getenv("DB_PASS", "sgrxm5ToNuALoEPs"),
        database=os.getenv("DB_NAME", "test"),
        ssl_ca=os.path.join(os.path.dirname(__file__), "secrets", "isrgrootx1.pem"),
        ssl_verify_cert=True
    )

# ===== Load your trained .h5 model and class mapping =====
MODEL_PATH = os.path.join("model", "plant_disease_prediction_model (1).h5")   # <-- ensure this file exists
CLASS_JSON_PATH = os.path.join("model", "class_indices.json")            # <-- ensure this exists

# Load model
model = load_model(MODEL_PATH, compile=False)
print("✅ Model loaded from:", MODEL_PATH)

# Load class mapping (index -> class name)
if os.path.exists(CLASS_JSON_PATH):
    class_indices = json.load(open(CLASS_JSON_PATH, 'r'))
    # class_indices should be { "0": "Apple___Apple_scab", ... } or {0: "name", ...}
    # Normalize keys to ints and create ordered list
    ordered = [None] * len(class_indices)
    for k, v in class_indices.items():
        ordered[int(k)] = v
    class_names = ordered
else:
    # Fallback: minimal list (but you should generate class_indices.json when saving the model)
    class_names = [
        'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
        'Blueberry___healthy', 'Cherry___healthy', 'Cherry___Powdery_mildew',
        'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust', 'Corn___healthy',
        'Corn___Northern_Leaf_Blight', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)',
        'Grape___healthy', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
        'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
        'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
        'Potato___healthy', 'Potato___Late_blight', 'Raspberry___healthy', 'Soybean___healthy',
        'Squash___Powdery_mildew', 'Strawberry___healthy', 'Strawberry___Leaf_scorch',
        'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___healthy', 'Tomato___Late_blight',
        'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
        'Tomato___Target_Spot', 'Tomato___Tomato_mosaic_virus', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus'
    ]
    print("⚠️ Warning: class_indices.json not found — using fallback class_names list.")

# ===== Preprocessing to match training =====
def preprocess_image_for_model(image_path, target_size=(224, 224)):
    img = Image.open(image_path).convert('RGB')
    img = img.resize(target_size)
    arr = np.array(img).astype('float32') / 255.0   # EXACTLY how you trained (rescale=1./255)
    arr = np.expand_dims(arr, axis=0)               # shape -> (1, 224, 224, 3)
    return arr

# ===== /detect Route =====
@app.route('/detect', methods=['GET', 'POST'])
def detect():
    prediction = None
    confidence = None
    filename = None
    explanation = ""
    explanation_symptoms_en = ""
    explanation_causes_en = ""
    explanation_treatment_en = ""
    explanation_pesticides_en = ""
    explanation_symptoms_kn = ""
    explanation_causes_kn = ""
    explanation_treatment_kn = ""
    explanation_pesticides_kn = ""

    if request.method == 'POST':
        file = request.files.get('image')
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Preprocess and predict using YOUR trained model
            img_array = preprocess_image_for_model(filepath)
            preds = model.predict(img_array)                # shape (1,38)
            pred_index = int(np.argmax(preds, axis=1)[0])
            prediction = class_names[pred_index]
            confidence = float(np.max(preds))               # e.g. 0.92

            # Gemini prompt (English + Kannada structured)
            prompt = f"""
You are an agricultural expert. Explain the plant disease: {prediction}.
Respond ONLY in this exact format:

### SYMPTOMS
(list symptoms in English)

### CAUSES
(list causes in English)

### TREATMENT
(list treatment methods in English)

### PESTICIDES
(list recommended pesticides in English)

### SYMPTOMS_KN
(list symptoms in Kannada)

### CAUSES_KN
(list causes in Kannada)

### TREATMENT_KN
(list treatment methods in Kannada)

### PESTICIDES_KN
(list recommended pesticides in Kannada)
"""

            try:
                response = gemini_model.generate_content(prompt)
                explanation = response.text

                # small extractor (robust-ish)
                def extract(section):
                    try:
                        return explanation.split(f"### {section}")[1].split("###")[0].strip()
                    except Exception:
                        return ""

                explanation_symptoms_en = extract("SYMPTOMS")
                explanation_causes_en = extract("CAUSES")
                explanation_treatment_en = extract("TREATMENT")
                explanation_pesticides_en = extract("PESTICIDES")
                explanation_symptoms_kn = extract("SYMPTOMS_KN")
                explanation_causes_kn = extract("CAUSES_KN")
                explanation_treatment_kn = extract("TREATMENT_KN")
                explanation_pesticides_kn = extract("PESTICIDES_KN")

            except Exception as e:
                explanation = f"⚠️ Gemini API Error: {str(e)}"

            # Save to DB (include confidence)
            if 'user' in session:
                user_id = session['user']['id']
                conn = get_db_connection()
                cur = conn.cursor()
                try:
                    cur.execute(
                        "INSERT INTO detections (user_id, image_path, disease_name, confidence) VALUES (%s, %s, %s, %s)",
                        (user_id, filename, prediction, confidence),
                    )
                    conn.commit()
                finally:
                    cur.close()
                    conn.close()
        else:
            flash("⚠️ No valid image uploaded.", "error")

    return render_template(
        "detect.html",
        prediction=prediction,
        confidence=confidence,
        image=filename,
        explanation=explanation,
        explanation_symptoms_en=explanation_symptoms_en,
        explanation_causes_en=explanation_causes_en,
        explanation_treatment_en=explanation_treatment_en,
        explanation_pesticides_en=explanation_pesticides_en,
        explanation_symptoms_kn=explanation_symptoms_kn,
        explanation_causes_kn=explanation_causes_kn,
        explanation_treatment_kn=explanation_treatment_kn,
        explanation_pesticides_kn=explanation_pesticides_kn,
        language="en",
    )

# ===== Auth Routes (login/signup/forgot) =====
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        phone = request.form['phone']
        password = request.form['password']

        conn = get_db_connection()
        cur = conn.cursor(dictionary=True)

        try:
            cur.execute("SELECT * FROM users WHERE phone=%s AND password=%s", (phone, password))
            user = cur.fetchone()
        finally:
            cur.close()
            conn.close()

        if user:
            session['user'] = {'id': user['id'], 'name': user['name'], 'phone': user['phone']}
            flash("✅ Logged in successfully!", "success")
            return redirect(url_for('home'))
        else:
            flash("⚠️ Invalid credentials", "error")

    return render_template('login.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form['name']
        phone = request.form['phone']
        password = request.form['password']

        conn = get_db_connection()
        cur = conn.cursor(dictionary=True)

        try:
            cur.execute("SELECT * FROM users WHERE phone=%s", (phone,))
            if cur.fetchone():
                flash("⚠️ Phone number already registered.", "error")
            else:
                cur.execute(
                    "INSERT INTO users (name, phone, password) VALUES (%s, %s, %s)",
                    (name, phone, password)
                )
                conn.commit()
                flash("✅ Account created! Please log in.", "success")
                return redirect(url_for('login'))
        finally:
            cur.close()
            conn.close()

    return render_template('signup.html')


@app.route('/forgot-password', methods=['GET','POST'])
def forgot_password():
    if request.method=='POST':
        phone = request.form['phone']
        new_password = request.form['new_password']
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE phone=%s",(phone,))
        if cur.fetchone():
            cur.execute("UPDATE users SET password=%s WHERE phone=%s",(new_password,phone))
            conn.commit()
            flash("✅ Password updated!","success")
            cur.close(); conn.close()
            return redirect(url_for('login'))
        else:
            flash("⚠️ Phone number not found!","error")
        cur.close(); conn.close()
    return render_template('forgot-password.html')

# ===== Dashboard & History =====
# ===== Dashboard & History =====
@app.route('/dashboard2')
def dashboard2():
    if 'user' not in session:
        return redirect(url_for('login'))

    user_id = session['user']['id']
    user_phone = session['user']['phone']

    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    try:
        # Fetch user detection history
        cur.execute("""
            SELECT id, crop_name, disease_name, confidence, detected_on, image_path 
            FROM detections 
            WHERE user_id=%s 
            ORDER BY detected_on DESC
        """, (user_id,))
        history = cur.fetchall()

        # Fetch user feedback reports
        cur.execute("""
            SELECT id, name, phone, message, images, created_at 
            FROM feedback 
            WHERE phone=%s 
            ORDER BY created_at DESC
        """, (user_phone,))
        reports = cur.fetchall()

    finally:
        cur.close()
        conn.close()

    return render_template(
        'dashboard2.html',
        name=session['user']['name'],
        phone=user_phone,
        history=history,
        reports=reports
    )


@app.route('/delete_history/<int:history_id>', methods=['POST'])
def delete_history(history_id):
    if 'user' not in session:
        return redirect(url_for('login'))

    user_id = session['user']['id']
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    # Fetch the correct column
    cur.execute("SELECT image_path FROM detections WHERE id=%s AND user_id=%s", (history_id, user_id))
    row = cur.fetchone()
    if row:
        image_path = row['image_path']
        cur.execute("DELETE FROM detections WHERE id=%s AND user_id=%s", (history_id, user_id))
        conn.commit()
        # Delete the file if it exists
        if image_path and os.path.exists(os.path.join(app.config['UPLOAD_FOLDER'], image_path)):
            os.remove(os.path.join(app.config['UPLOAD_FOLDER'], image_path))

    cur.close()
    conn.close()
    return redirect(url_for('dashboard2'))


@app.route('/delete_report/<int:report_id>', methods=['POST'])
def delete_report(report_id):
    if 'user' not in session:
        return redirect(url_for('login'))

    user_phone = session['user']['phone']
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    try:
        cur.execute("SELECT images FROM feedback WHERE id=%s AND phone=%s", (report_id, user_phone))
        row = cur.fetchone()
        if row:
            image_paths = row['images']
            cur.execute("DELETE FROM feedback WHERE id=%s AND phone=%s", (report_id, user_phone))
            conn.commit()

            if image_paths:
                for filename in image_paths.split(','):
                    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    if os.path.exists(file_path):
                        os.remove(file_path)
    finally:
        cur.close()
        conn.close()

    return redirect(url_for('dashboard2'))



# ===== Feedback =====
@app.route('/report', methods=['GET', 'POST'])
def report():
    if request.method == 'POST':
        if 'user' in session:
            name = session['user']['name']
            phone = session['user']['phone']
        else:
            name = request.form.get('name')
            phone = request.form.get('phone')

        message = request.form.get('message')
        image_filenames = []
        if 'images' in request.files:
            files = request.files.getlist('images')
            for file in files:
                if file and allowed_file(file.filename):
                    filename = secure_filename(file.filename)
                    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    file.save(filepath)
                    image_filenames.append(filename)  # Save only the filename

        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO feedback (name, phone, message, images) VALUES (%s, %s, %s, %s)",
            (name, phone, message, ','.join(image_filenames))  # Store filenames, not full paths
        )
        conn.commit()
        cur.close()
        conn.close()
        flash('Thank you for your feedback!', 'success')
        return redirect(url_for('report'))

    return render_template('report.html')



# ===== Static Pages =====
@app.route('/')
def home(): return render_template('index.html')
@app.route('/dashboard')
def dashboard(): return render_template('dashboard.html')
@app.route('/logout')
def logout(): session.clear(); flash("You've been logged out.","info"); return redirect(url_for('home'))
@app.route('/weather')
def weather(): return render_template('weather.html')
@app.route('/pesticide')
def pesticide(): return render_template('pesticide.html')
@app.route('/advisory')
def advisory(): return render_template('advisory.html')
@app.route('/voice')
def voice(): return render_template('voice.html')
@app.route('/market')
def market(): return render_template('market.html')
@app.route('/storelocator')
def storelocator(): return render_template('storelocator.html')

# ===== Run App =====
if __name__=='__main__':
    app.run(debug=True)
