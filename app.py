from flask import Flask, request, render_template, jsonify
import numpy as np
import os
import json
from PIL import Image
import io
import base64
from datetime import datetime

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ── Load model & class map ─────────────────────────────────────────────────
model = None
idx_to_class = {}

def load_model_and_classes():
    global model, idx_to_class
    try:
        from tensorflow.keras.models import load_model
        model = load_model('fruit_freshness_vgg16_model.h5')
        print("✅ Model loaded")
    except Exception as e:
        print(f"⚠️  Could not load model: {e}")

    try:
        with open('classes (1).json', 'r') as f:
            class_indices = json.load(f)
        idx_to_class = {v: k for k, v in class_indices.items()}
        print("✅ Classes loaded:", idx_to_class)
    except Exception as e:
        print(f"⚠️  Could not load classes: {e}")

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)

# ── Routes ─────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/blog')
def blog():
    return render_template('blog.html')

@app.route('/blog-single')
def blog_single():
    return render_template('blog-single.html')

@app.route('/portfolio-details')
def portfolio_details():
    return render_template('portfolio-details.html')

@app.route('/predict-page')
def predict_page():
    return render_template('ipython.html')

# ── Prediction endpoint ────────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        image_bytes = file.read()

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        with open(filepath, 'wb') as f:
            f.write(image_bytes)

        if model is not None and idx_to_class:
            arr        = preprocess_image(image_bytes)
            preds      = model.predict(arr)
            idx        = int(np.argmax(preds[0]))
            confidence = int(preds[0][idx] * 100)
            label      = idx_to_class.get(idx, "Unknown").replace('_', ' ').title()
            result     = f"{label} ({confidence}%)"
        else:
            result = "Model not loaded – Demo Mode"

        ext     = file.filename.rsplit('.', 1)[-1].lower()
        mime    = 'image/jpeg' if ext in ['jpg', 'jpeg'] else f'image/{ext}'
        img_b64 = base64.b64encode(image_bytes).decode('utf-8')

        return jsonify({'result': result, 'image': f'data:{mime};base64,{img_b64}'})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Contact endpoint ───────────────────────────────────────────────────────
@app.route('/contact', methods=['POST'])
def contact():
    try:
        data = {
            'name'   : request.form.get('name', '').strip(),
            'email'  : request.form.get('email', '').strip(),
            'subject': request.form.get('subject', '').strip(),
            'message': request.form.get('message', '').strip(),
            'time'   : datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        if not all([data['name'], data['email'], data['message']]):
            return jsonify({'success': False, 'error': 'Please fill in all required fields.'}), 400

        contacts = []
        if os.path.exists('contacts.json'):
            with open('contacts.json', 'r') as f:
                contacts = json.load(f)

        contacts.append(data)
        with open('contacts.json', 'w') as f:
            json.dump(contacts, f, indent=2)

        print(f"📩 New contact from: {data['name']} <{data['email']}>")
        return jsonify({'success': True})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    load_model_and_classes()
    app.run(debug=True)