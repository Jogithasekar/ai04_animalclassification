# Image Classification Web Application

A simple web application for image classification using three machine learning algorithms: KNN, Naive Bayes, and Logistic Regression.

## Features

- 🖼️ Upload images via drag-and-drop or file selection
- 🤖 Three ML algorithms: KNN, Naive Bayes, and Logistic Regression
- 🎨 Modern and responsive UI
- 📊 Real-time classification results

## Setup Instructions

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
python app.py
```

The application will:
- Start a Flask server on `http://localhost:5000`
- Automatically download and train models on CIFAR-10 dataset (first run only)
- Extract features using VGG16 pre-trained model

### 3. Open in Browser

Open `http://localhost:5000` in your web browser.

## How It Works

1. **Feature Extraction**: Uses VGG16 (pre-trained on ImageNet) to extract features from uploaded images
2. **Classification**: Three algorithms make predictions:
   - **KNN (K-Nearest Neighbors)**: Classifies based on similarity to training examples
   - **Naive Bayes**: Probabilistic classifier based on Bayes' theorem
   - **Logistic Regression**: Linear classifier using logistic function
3. **Training**: Models are trained on CIFAR-10 dataset (10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)

## File Structure

```
.
├── app.py              # Flask backend with ML models
├── index.html          # Frontend webpage
├── requirements.txt    # Python dependencies
├── README.md          # This file
└── models/            # Saved models (created automatically)
    └── classifiers.pkl
```

## API Endpoints

- `GET /` - Serves the main webpage
- `POST /classify` - Classifies uploaded image
- `POST /train` - Retrains the models

## Notes

- First run will take time to download CIFAR-10 dataset and train models
- Models are saved in `models/classifiers.pkl` for faster subsequent runs
- The application uses a subset of CIFAR-10 (1000 samples) for faster training
- For production use, consider training on a larger dataset or your custom dataset

## Troubleshooting

- If models fail to load, delete the `models/` folder and restart the application
- Ensure you have sufficient disk space for TensorFlow and CIFAR-10 dataset
- Make sure port 5000 is not in use by another application

