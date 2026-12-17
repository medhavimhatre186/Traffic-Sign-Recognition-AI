# 🚦 Traffic Sign Recognition AI

### Deep Learning-Based Traffic Sign Classification System

A computer vision and deep learning project that recognizes and classifies traffic signs from uploaded images using **Custom CNN** and **MobileNetV2 Transfer Learning**.

The application is built with Python, TensorFlow, and Streamlit, featuring an interactive prediction interface and model performance dashboard.

---

## 📌 Project Overview

Traffic sign recognition is an important computer vision task with applications in driver assistance systems and autonomous vehicle research.

This project develops an image classification system that identifies traffic signs across 43 categories using the German Traffic Sign Recognition Benchmark (GTSRB) dataset.

Two deep learning architectures are trained and evaluated:

- Custom Convolutional Neural Network (CNN)
- MobileNetV2 using transfer learning

The trained models are integrated into a Streamlit web application for interactive image classification.

## ✨ Key Features

- Traffic sign image classification.
- Support for 43 traffic sign categories.
- Two trained deep learning models.
- Custom CNN image classification.
- MobileNetV2 transfer learning.
- Image preprocessing and augmentation.
- Top-3 prediction probabilities.
- Prediction confidence display.
- Model performance comparison dashboard.
- Interactive Plotly visualizations.
- Streamlit web application.

## 🧠 Models and Performance

Both models were evaluated on the GTSRB test dataset.

| Evaluation Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 98.18% | 82.09% |
| Precision | 98.42% | 82.50% |
| Recall | 98.18% | 82.09% |
| F1 Score | 98.20% | 81.89% |

**Best-performing model:** Custom CNN, with 98.18% test accuracy.

These are the results from the completed experiments. The scores are not a guarantee of performance on new or real-world images.

## 🗂️ Dataset

**German Traffic Sign Recognition Benchmark (GTSRB)**

Dataset characteristics:

- 43 traffic sign classes.
- Training and test images.
- Different traffic sign shapes, colors, and categories.
- Images processed and resized before model training.

The dataset is not included in this repository. Please obtain it separately from the official GTSRB dataset source.

## ⚙️ Project Workflow

1. Dataset collection and exploration.
2. Image preprocessing and resizing.
3. Data augmentation.
4. Training and validation dataset preparation.
5. Custom CNN model development.
6. MobileNetV2 transfer learning.
7. Model evaluation using classification metrics.
8. Saving trained models.
9. Streamlit application development.
10. Interactive image prediction and model comparison.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | TensorFlow, Keras |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow |
| Data Visualization | Plotly |
| Web Application | Streamlit |
| Model Development | Google Colab |
| Development Environment | VS Code |

## 📁 Repository Structure

```text
Traffic_Sign_Recognition/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── traffic_sign_model_comparison.csv
│
├── models/
│   ├── traffic_sign_cnn_model.keras
│   └── traffic_sign_mobilenet_model.keras
│
└── sample_images/
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd Traffic_Sign_Recognition
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🖥️ Application Modules

### 1. Traffic Sign Prediction

Upload a traffic sign image and select either Custom CNN or MobileNetV2 to generate a classification result.

### 2. Model Performance Dashboard

Compare both trained models using:

- Accuracy
- Precision
- Recall
- F1 Score

The dashboard includes interactive charts and detailed evaluation results.

### 3. About Project

Explore the project objectives, dataset, model architectures, workflow, and technology stack.

## 📊 Evaluation

The models are compared using standard classification metrics:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** Proportion of predicted positive classifications that are correct, calculated in a weighted multi-class manner.
- **Recall:** Proportion of actual class instances correctly identified, calculated in a weighted multi-class manner.
- **F1 Score:** Weighted harmonic mean of precision and recall.

## 🔮 Future Enhancements

- Real-time traffic sign detection using a camera.
- Object detection using YOLO.
- Model optimization for edge devices.
- Explainable AI for image predictions.
- Deployment through a cloud platform.
- Testing on additional real-world traffic sign images.

## ⚠️ Limitations

This project is an educational image-classification prototype. Predictions depend on image quality and similarity to the training data. It has not been validated for real-time vehicle deployment or safety-critical autonomous driving.

## 👩‍💻 Author

Developed as a Data Science and Machine Learning portfolio project.

**Project:** Traffic Sign Recognition AI  
**Domain:** Deep Learning | Computer Vision | Machine Learning

---

⭐ If you find this project interesting, consider starring the repository!
