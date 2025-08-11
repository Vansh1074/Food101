import os
from flask import Flask, render_template, request, send_from_directory
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
from PIL import Image  

app = Flask(__name__)

#  image dimensions and model path 
IMG_WIDTH = 224
IMG_HEIGHT = 224
MODEL_PATH = 'food_101_model.07-0.78.hdf5'  
CLASS_LABELS = None
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Loading the trained model globally
try:
    model = load_model(MODEL_PATH)

    # Loading class labels 
    def load_class_labels(train_dir='Data/train'):
        return sorted(os.listdir(train_dir))

    CLASS_LABELS = load_class_labels()
    if not CLASS_LABELS:
        raise FileNotFoundError("Could not load class labels from 'Data/train'.")

    print("Model and class labels loaded successfully.")
except Exception as e:
    print(f"Error loading model or class labels: {e}")
    model = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_food(img_path):
    try:
        img = load_img(img_path, target_size=(IMG_WIDTH, IMG_HEIGHT))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0

        if model:
            predictions = model.predict(img_array)
            predicted_class_index = np.argmax(predictions)
            confidence = predictions[0][predicted_class_index]
            if(confidence<0.2):
                return "Could not determine class label. This is most likely not a food image"
            if CLASS_LABELS and 0 <= predicted_class_index < len(CLASS_LABELS):
                
                predicted_class_label = CLASS_LABELS[predicted_class_index]
                return predicted_class_label, float(confidence)
            else:
                return "Error: Could not determine class label.", None
        else:
            return "Error: Model not loaded.", None
    except Exception as e:
        return f"Error during prediction: {e}", None

@app.route('/', methods=['GET', 'POST'])
def upload_predict():
    if request.method == 'POST':
        file = request.files.get('file')  
        if file is None:
            return render_template('index.html', error='No file part')
        if file.filename == '':
            return render_template('index.html', error='No selected file')
        if file and allowed_file(file.filename):
            try:
                filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                file.save(filename)
                prediction, confidence = predict_food(filename)
                only_filename = os.path.basename(filename)
                return render_template('index.html', prediction=prediction, confidence=f"{confidence:.4f}", image_filename=only_filename)
            except Exception as e:
                return render_template('index.html', error="Error : This is most likely not an food image")
        else:
            return render_template('index.html', error='Allowed image types are png, jpg, jpeg')
    return render_template('index.html')

@app.route('/uploads/<filename>')
def send_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True, host='0.0.0.0')