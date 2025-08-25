from flask import Flask, render_template, request, redirect, url_for
import tensorflow as tf
from keras.models import load_model
import numpy as np
from PIL import Image
import os
app = Flask(__name__)
model = load_model("xray_model.h5")
labels = ["Normal", "Pneumonia"]

def predict_image(img_path):
    image = Image.open(img_path).convert("RGB").resize((150, 150))
    image = np.expand_dims(np.array(image) / 255.0, axis=0)
    prediction = model.predict(image)
    return labels[np.argmax(prediction)]

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/dashboard')
def dashboard():
    return render_template("dashboard.html")

@app.route('/records')
def records():
    return render_template("records.html")

@app.route('/history')
def history():
    return render_template("history.html")

@app.route('/search')
def search():
    return render_template("search.html")

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(url_for('home'))

    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('home'))

    if file:
        file_path = os.path.join("static", "uploaded_image.png")
        file.save(file_path)
        result = predict_image(file_path)
        return render_template("index.html", prediction=result, image_path=file_path)
    

if __name__ == "__main__":
    app.run(debug=True)


