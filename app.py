from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
from PIL import Image
import io
import os
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing import image as keras_image
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__, static_folder='.')
CORS(app)

# Global variables
vgg_model = None
knn_model = None
nb_model = None
lr_model = None
scaler = None
class_names = None
MODEL_DIR = 'models'
MODEL_FILE = os.path.join(MODEL_DIR, 'classifiers.pkl')

# Initialize VGG16 for feature extraction
def init_vgg():
    global vgg_model
    if vgg_model is None:
        vgg_model = VGG16(weights='imagenet', include_top=False, pooling='avg')
        print("VGG16 model loaded for feature extraction")
    return vgg_model

# Extract features from image
def extract_features(img):
    """Extract features from image using VGG16"""
    try:
        # Resize image to 224x224 (VGG16 input size)
        img = img.resize((224, 224))
        
        # Convert to array and preprocess
        img_array = keras_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # Extract features
        features = vgg_model.predict(img_array, verbose=0)
        return features.flatten()
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

# Load or create models
def load_or_create_models():
    global knn_model, nb_model, lr_model, scaler, class_names
    
    # Create model directory if it doesn't exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    if os.path.exists(MODEL_FILE):
        try:
            with open(MODEL_FILE, 'rb') as f:
                data = pickle.load(f)
                knn_model = data['knn']
                nb_model = data['nb']
                lr_model = data['lr']
                scaler = data['scaler']
                class_names = data['class_names']
            print("Models loaded from file")
            return True
        except Exception as e:
            print(f"Error loading models: {e}")
    
    # If models don't exist, train on CIFAR-10 dataset
    print("Training new models on CIFAR-10 dataset...")
    return train_models_on_cifar10()

def train_models_on_cifar10():
    """Train models on CIFAR-10 dataset"""
    global knn_model, nb_model, lr_model, scaler, class_names
    
    try:
        # Load CIFAR-10 dataset
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        
        # CIFAR-10 class names
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck']
        
        # Use a subset for faster training (1000 samples)
        sample_size = 1000
        indices = np.random.choice(len(x_train), sample_size, replace=False)
        x_sample = x_train[indices]
        y_sample = y_train[indices].flatten()
        
        print(f"Extracting features from {sample_size} images...")
        # Extract features using VGG16
        features_list = []
        for i, img_array in enumerate(x_sample):
            img = Image.fromarray(img_array)
            features = extract_features(img)
            if features is not None:
                features_list.append(features)
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{sample_size} images")
        
        X = np.array(features_list)
        y = y_sample[:len(features_list)]
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train_split, y_test_split = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        print("Training KNN...")
        knn_model = KNeighborsClassifier(n_neighbors=5)
        knn_model.fit(X_train, y_train_split)
        
        print("Training Naive Bayes...")
        nb_model = GaussianNB()
        nb_model.fit(X_train, y_train_split)
        
        print("Training Logistic Regression...")
        lr_model = LogisticRegression(max_iter=1000, random_state=42)
        lr_model.fit(X_train, y_train_split)
        
        # Evaluate models
        knn_acc = knn_model.score(X_test, y_test_split)
        nb_acc = nb_model.score(X_test, y_test_split)
        lr_acc = lr_model.score(X_test, y_test_split)
        
        print(f"KNN Accuracy: {knn_acc:.2%}")
        print(f"Naive Bayes Accuracy: {nb_acc:.2%}")
        print(f"Logistic Regression Accuracy: {lr_acc:.2%}")
        
        # Save models
        with open(MODEL_FILE, 'wb') as f:
            pickle.dump({
                'knn': knn_model,
                'nb': nb_model,
                'lr': lr_model,
                'scaler': scaler,
                'class_names': class_names
            }, f)
        
        print("Models trained and saved successfully!")
        return True
        
    except Exception as e:
        print(f"Error training models: {e}")
        return False

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/classify', methods=['POST'])
def classify_image():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Load and preprocess image
        img = Image.open(io.BytesIO(file.read()))
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Extract features
        features = extract_features(img)
        if features is None:
            return jsonify({'error': 'Failed to extract features from image'}), 500
        
        # Ensure models are loaded
        if knn_model is None or nb_model is None or lr_model is None:
            if not load_or_create_models():
                return jsonify({'error': 'Models not available. Please train models first.'}), 500
        
        # Scale features
        features_scaled = scaler.transform([features])
        
        # Make predictions
        knn_pred = knn_model.predict(features_scaled)[0]
        nb_pred = nb_model.predict(features_scaled)[0]
        lr_pred = lr_model.predict(features_scaled)[0]
        
        # Get class names
        knn_class = class_names[int(knn_pred)]
        nb_class = class_names[int(nb_pred)]
        lr_class = class_names[int(lr_pred)]
        
        return jsonify({
            'knn': knn_class,
            'naive_bayes': nb_class,
            'logistic_regression': lr_class
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/train', methods=['POST'])
def train_models():
    """Endpoint to retrain models"""
    try:
        success = train_models_on_cifar10()
        if success:
            return jsonify({'message': 'Models trained successfully'})
        else:
            return jsonify({'error': 'Failed to train models'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("=" * 50)
    print("Starting Image Classification Server")
    print("=" * 50)
    
    # Initialize VGG16
    print("\n[1/3] Loading VGG16 model for feature extraction...")
    try:
        init_vgg()
        print("✓ VGG16 loaded successfully")
    except Exception as e:
        print(f"✗ Error loading VGG16: {e}")
        exit(1)
    
    # Load or create models
    print("\n[2/3] Initializing ML models...")
    try:
        load_or_create_models()
        print("✓ Models ready")
    except Exception as e:
        print(f"✗ Error initializing models: {e}")
        exit(1)
    
    print("\n[3/3] Starting Flask server...")
    print("=" * 50)
    print("Server running at: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)

