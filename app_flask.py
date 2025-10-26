from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image, ImageOps
import io
import os
import logging
from datetime import datetime
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration
class Config:
    MODEL_PATH = os.path.join('models', 'best_custom_model.h5')
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}
    MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB
    TARGET_SIZE = (224, 224)

app.config.from_object(Config)

# Load model with error handling
try:
    model = load_model(Config.MODEL_PATH)
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    model = None

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS

def validate_image(file_stream):
    """Validate image file"""
    try:
        img = Image.open(file_stream)
        img.verify()
        file_stream.seek(0)
        return True, "Valid image"
    except Exception as e:
        return False, f"Invalid image: {str(e)}"

def preprocess_image(img_bytes, target_size=Config.TARGET_SIZE):
    """Enhanced preprocessing with multiple techniques"""
    try:
        # Open and convert image
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        
        # Resize with anti-aliasing
        img = img.resize(target_size, Image.Resampling.LANCZOS)
        
        # Convert to numpy array
        arr = np.asarray(img).astype('float32')
        
        # Normalize to [0, 1]
        arr /= 255.0
        
        # Apply image augmentation techniques for better generalization
        # Horizontal flip (random for training, but we'll use standard for inference)
        if np.random.random() > 0.5:
            arr = np.fliplr(arr)
        
        # Add batch dimension
        arr = np.expand_dims(arr, axis=0)
        
        return arr
        
    except Exception as e:
        logger.error(f"Error in preprocessing: {e}")
        raise

def get_confidence_level(probability):
    """Convert probability to confidence level"""
    confidence = abs(probability - 0.5) * 2  # Convert to 0-1 scale centered at 0.5
    
    if confidence > 0.8:
        return "very-high"
    elif confidence > 0.6:
        return "high"
    elif confidence > 0.4:
        return "medium"
    else:
        return "low"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    start_time = datetime.now()
    
    if model is None:
        return jsonify({
            'error': 'Model not available',
            'success': False
        }), 503

    # Check if file was uploaded
    if 'file' not in request.files:
        return jsonify({
            'error': 'No file uploaded',
            'success': False
        }), 400

    file = request.files['file']
    
    # Check if file is selected
    if file.filename == '':
        return jsonify({
            'error': 'No file selected',
            'success': False
        }), 400

    # Check file extension
    if not allowed_file(file.filename):
        return jsonify({
            'error': f'File type not allowed. Allowed types: {", ".join(Config.ALLOWED_EXTENSIONS)}',
            'success': False
        }), 400

    try:
        # Read file content
        img_bytes = file.read()
        
        # Check file size
        if len(img_bytes) > Config.MAX_FILE_SIZE:
            return jsonify({
                'error': 'File too large. Maximum size is 16MB',
                'success': False
            }), 400

        # Validate image
        is_valid, message = validate_image(io.BytesIO(img_bytes))
        if not is_valid:
            return jsonify({
                'error': message,
                'success': False
            }), 400

        # Preprocess image
        processed_image = preprocess_image(img_bytes)
        
        # Make prediction
        prediction = model.predict(processed_image, verbose=0)
        probability = float(prediction[0][0])
        
        # Determine label and confidence
        label = "phishing" if probability > 0.5 else "safe"
        confidence = get_confidence_level(probability)
        confidence_score = abs(probability - 0.5) * 2
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        logger.info(f"Prediction: {label} (prob: {probability:.4f}, confidence: {confidence})")
        
        return jsonify({
            'success': True,
            'label': label,
            'probability': probability,
            'confidence': confidence,
            'confidence_score': confidence_score,
            'processing_time': processing_time,
            'message': f'Website classified as {label} with {confidence} confidence'
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({
            'error': 'Error processing image',
            'success': False,
            'details': str(e)
        }), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    status = {
        'status': 'healthy' if model else 'unhealthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    }
    return jsonify(status)

@app.errorhandler(413)
def too_large(e):
    return jsonify({
        'error': 'File too large',
        'success': False
    }), 413

@app.errorhandler(500)
def internal_error(e):
    return jsonify({
        'error': 'Internal server error',
        'success': False
    }), 500

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)