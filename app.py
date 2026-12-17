
import os
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import plotly.express as px

from PIL import Image, ImageOps


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="TrafficSign AI | Recognition System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CNN_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "traffic_sign_cnn_model.keras"
)

MOBILENET_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "traffic_sign_mobilenet_model.keras"
)

CSV_PATH = os.path.join(
    BASE_DIR, "traffic_sign_model_comparison.csv"
)


# =========================================================
# CLASS NAMES
# =========================================================

CLASS_NAMES = {
    0: "Speed limit (20 km/h)",
    1: "Speed limit (30 km/h)",
    2: "Speed limit (50 km/h)",
    3: "Speed limit (60 km/h)",
    4: "Speed limit (70 km/h)",
    5: "Speed limit (80 km/h)",
    6: "End of speed limit (80 km/h)",
    7: "Speed limit (100 km/h)",
    8: "Speed limit (120 km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons"
}


# =========================================================
# PROFESSIONAL UI DESIGN
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 15% 5%, #172d4c 0%, transparent 30%),
        #0b1220;
    color: #e5edf8;
}

[data-testid="stHeader"] {
    background: rgba(11, 18, 32, 0.85);
}

[data-testid="stSidebar"] {
    background: #101b2d;
    border-right: 1px solid #26364d;
}

[data-testid="stSidebar"] * {
    color: #dbeafe;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(120deg, #172c49, #123d58);
    border: 1px solid #315779;
    border-radius: 20px;
    padding: 30px;
    margin-bottom: 24px;
}

.hero h1 {
    color: #f8fafc;
    font-size: 35px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #b9d4eb;
    font-size: 15px;
    margin-top: 10px;
    margin-bottom: 0;
}

.eyebrow {
    color: #38bdf8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.section-heading {
    font-size: 23px;
    font-weight: 750;
    color: #eaf4ff;
    margin-top: 15px;
    margin-bottom: 5px;
}

.section-description {
    color: #94a9c3;
    font-size: 14px;
    margin-bottom: 20px;
}

.info-card {
    background: linear-gradient(145deg, #18263a, #142033);
    border: 1px solid #2c405b;
    border-radius: 16px;
    padding: 20px;
    min-height: 125px;
}

.info-card h4 {
    color: #9bb4d0;
    font-size: 13px;
    font-weight: 600;
    margin: 0 0 12px 0;
}

.info-card h2 {
    color: #f0f7ff;
    font-size: 26px;
    font-weight: 800;
    margin: 0;
}

.info-card p {
    color: #7dd3fc;
    font-size: 12px;
    margin-top: 8px;
}

.prediction-card {
    background: linear-gradient(145deg, #163a48, #142d3c);
    border: 1px solid #24748a;
    border-radius: 18px;
    padding: 25px;
    margin: 15px 0;
}

.prediction-card h2 {
    color: #ffffff;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

.prediction-card p {
    color: #a5e8f7;
    font-size: 13px;
    margin-bottom: 5px;
}

.upload-card {
    background: #142238;
    border: 1px solid #2b415e;
    border-radius: 16px;
    padding: 20px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #192a40, #142237);
    border: 1px solid #304761;
    padding: 18px;
    border-radius: 15px;
}

div[data-testid="stMetricLabel"] {
    color: #a7bdd5;
}

div[data-testid="stMetricValue"] {
    color: #7dd3fc;
    font-weight: 800;
}

.stButton > button {
    background: linear-gradient(90deg, #0284c7, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
}

.stButton > button:hover {
    border: 1px solid #7dd3fc;
    color: white;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg, #0284c7, #38bdf8);
}

div[data-testid="stFileUploader"] {
    background: #142238;
    border: 1px dashed #45617f;
    border-radius: 14px;
    padding: 12px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #304761;
    border-radius: 12px;
}

hr {
    border-color: #2a3c53;
}

.footer {
    text-align: center;
    color: #8297b0;
    font-size: 12px;
    padding: 18px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# REUSABLE UI FUNCTIONS
# =========================================================

def show_hero(eyebrow, title, description):

    st.markdown(f"""
    <div class="hero">
        <div class="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p>{description}</p>
    </div>
    """, unsafe_allow_html=True)


def show_section(title, description=""):

    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )

    if description:
        st.markdown(
            f'<div class="section-description">{description}</div>',
            unsafe_allow_html=True
        )


def show_kpi(title, value, subtitle):

    st.markdown(f"""
    <div class="info-card">
        <h4>{title}</h4>
        <h2>{value}</h2>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_cnn_model():

    if not os.path.exists(CNN_MODEL_PATH):
        raise FileNotFoundError(
            f"Custom CNN model not found: {CNN_MODEL_PATH}"
        )

    return tf.keras.models.load_model(CNN_MODEL_PATH)


@st.cache_resource
def load_mobilenet_model():

    if not os.path.exists(MOBILENET_MODEL_PATH):
        raise FileNotFoundError(
            f"MobileNetV2 model not found: {MOBILENET_MODEL_PATH}"
        )

    return tf.keras.models.load_model(MOBILENET_MODEL_PATH)


# =========================================================
# EVALUATION RESULTS
# =========================================================

@st.cache_data
def load_evaluation_results():

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"Evaluation CSV not found: {CSV_PATH}"
        )

    results = pd.read_csv(CSV_PATH)

    required_columns = [
        "Model", "Accuracy", "Precision", "Recall", "F1 Score"
    ]

    if not all(col in results.columns for col in required_columns):
        raise ValueError(
            "Evaluation CSV is missing required columns."
        )

    for column in required_columns[1:]:
        results[column] = pd.to_numeric(
            results[column], errors="raise"
        )

    return results


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image, model_type):

    image = ImageOps.exif_transpose(image).convert("RGB")

    if model_type == "Custom CNN":

        image = image.resize((32, 32))

        image_array = np.array(
            image, dtype=np.float32
        ) / 255.0

    else:

        image = image.resize((96, 96))

        image_array = np.array(
            image, dtype=np.float32
        )

        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )

    return np.expand_dims(image_array, axis=0)


# =========================================================
# PREDICTION
# =========================================================

def predict_sign(model, image, model_type):

    processed_image = preprocess_image(
        image, model_type
    )

    probabilities = model.predict(
        processed_image, verbose=0
    )[0]

    predicted_class = int(np.argmax(probabilities))

    confidence = float(
        probabilities[predicted_class]
    ) * 100

    top_indices = np.argsort(probabilities)[-3:][::-1]

    top_predictions = []

    for index in top_indices:

        top_predictions.append({
            "Sign": CLASS_NAMES[int(index)],
            "Confidence": float(probabilities[index]) * 100
        })

    return predicted_class, confidence, top_predictions


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🚦 TrafficSign AI")

    st.caption("INTELLIGENT RECOGNITION PLATFORM")

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Traffic Sign Prediction",
            "Model Performance Dashboard",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### PROJECT OVERVIEW")

    st.markdown("""
    **Dataset:** GTSRB

    **Classes:** 43

    **Architecture:** CNN + MobileNetV2

    **Framework:** TensorFlow
    """)

    st.divider()

    st.caption("Deep Learning | Computer Vision | AI")


# =========================================================
# PAGE 1: PREDICTION
# =========================================================

if page == "Traffic Sign Prediction":

    show_hero(
        "AI-POWERED COMPUTER VISION",
        "Traffic Sign Recognition",
        "Upload a traffic sign image and let deep learning identify its category."
    )

    show_section(
        "Image Classification Workspace",
        "Select a trained model and upload an image to generate a prediction."
    )

    model_type = st.selectbox(
        "Select Deep Learning Model",
        ["Custom CNN", "MobileNetV2"]
    )

    st.caption(
        "Custom CNN accepts 32 × 32 inputs. MobileNetV2 uses 96 × 96 inputs."
    )

    st.divider()

    col1, col2 = st.columns([1, 1], gap="large")

    uploaded_file = None

    with col1:

        st.markdown("### 📤 Upload Image")

        uploaded_file = st.file_uploader(
            "Choose a traffic sign image",
            type=["jpg", "jpeg", "png", "ppm"],
            help="Upload a clear traffic sign image."
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Traffic Sign",
                use_container_width=True
            )

        else:

            st.markdown("""
            <div class="upload-card">
                <h3>📷 Image Input</h3>
                <p style="color:#94a9c3;">
                Upload a traffic sign image to begin classification.
                </p>
                <p style="color:#7dd3fc;">
                Supported formats: JPG, JPEG, PNG, PPM
                </p>
            </div>
            """, unsafe_allow_html=True)

    with col2:

        st.markdown("### 🎯 AI Prediction")

        if uploaded_file is not None:

            try:

                with st.spinner(
                    f"Analyzing image using {model_type}..."
                ):

                    if model_type == "Custom CNN":
                        model = load_cnn_model()
                    else:
                        model = load_mobilenet_model()

                    predicted_class, confidence, top_predictions = predict_sign(
                        model,
                        image,
                        model_type
                    )

                st.success("Classification completed successfully!")

                st.markdown(f"""
                <div class="prediction-card">
                    <p>DETECTED TRAFFIC SIGN</p>
                    <h2>{CLASS_NAMES[predicted_class]}</h2>
                    <p>Predicted class ID: {predicted_class}</p>
                </div>
                """, unsafe_allow_html=True)

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                show_section(
                    "Top 3 Predictions",
                    "The model's three highest probability classes."
                )

                for rank, prediction in enumerate(
                    top_predictions, start=1
                ):

                    st.write(
                        f"**{rank}. {prediction['Sign']}**"
                    )

                    st.progress(
                        min(
                            1.0,
                            prediction["Confidence"] / 100
                        )
                    )

                    st.caption(
                        f"{prediction['Confidence']:.2f}% confidence"
                    )

                if confidence < 60:

                    st.warning(
                        "The model has relatively low confidence. "
                        "Please verify the traffic sign manually."
                    )

                elif confidence >= 90:

                    st.success(
                        "The model produced a high-confidence prediction."
                    )

                st.caption(f"Model used: {model_type}")

            except Exception as e:

                st.error("Prediction failed. Please check the model files.")

                st.exception(e)

        else:

            st.info(
                "Your prediction results will appear here after uploading an image."
            )

            st.markdown("""
            **How it works**

            1. Upload a traffic sign image.
            2. Select a deep learning model.
            3. The model processes the image.
            4. View the predicted class and confidence.
            """)


# =========================================================
# PAGE 2: MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance Dashboard":

    show_hero(
        "MODEL EVALUATION & ANALYTICS",
        "Performance Dashboard",
        "Compare deep learning architectures using classification metrics."
    )

    show_section(
        "Model Performance Overview",
        "Evaluation results from the completed GTSRB test-set experiments."
    )

    try:

        results = load_evaluation_results()

        best_model = results.loc[
            results["Accuracy"].idxmax()
        ]

        # KPI CARDS

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            show_kpi(
                "BEST MODEL",
                best_model["Model"],
                "Highest test accuracy"
            )

        with col2:
            show_kpi(
                "BEST ACCURACY",
                f"{best_model['Accuracy'] * 100:.2f}%",
                "Test-set accuracy"
            )

        with col3:
            show_kpi(
                "MODELS EVALUATED",
                str(len(results)),
                "Deep learning architectures"
            )

        with col4:
            show_kpi(
                "CLASS CATEGORIES",
                "43",
                "GTSRB traffic sign classes"
            )

        st.divider()

        # ACCURACY COMPARISON

        show_section(
            "🏆 Accuracy Comparison",
            "Compare the test accuracy achieved by each model."
        )

        fig_accuracy = px.bar(
            results,
            x="Model",
            y="Accuracy",
            color="Model",
            text="Accuracy",
            color_discrete_sequence=[
                "#38bdf8", "#818cf8", "#2dd4bf"
            ],
            template="plotly_dark"
        )

        fig_accuracy.update_traces(
            texttemplate="%{text:.2%}",
            textposition="outside",
            marker_line_width=0,
            cliponaxis=False
        )

        fig_accuracy.update_layout(
            height=400,
            yaxis_title="Accuracy",
            xaxis_title="",
            yaxis_range=[0, 1.12],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                color="#dbeafe",
                family="Inter"
            ),
            margin=dict(t=35, b=30),
            showlegend=False
        )

        st.plotly_chart(
            fig_accuracy,
            use_container_width=True
        )

        st.divider()

        # OVERALL METRIC COMPARISON

        show_section(
            "📊 Overall Model Evaluation",
            "Accuracy, precision, recall and F1-score comparison."
        )

        metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        chart_data = results.melt(
            id_vars="Model",
            value_vars=metrics,
            var_name="Metric",
            value_name="Score"
        )

        fig_comparison = px.bar(
            chart_data,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text="Score",
            color_discrete_sequence=[
                "#38bdf8", "#818cf8", "#2dd4bf"
            ],
            template="plotly_dark"
        )

        fig_comparison.update_traces(
            texttemplate="%{text:.2%}",
            textposition="outside",
            cliponaxis=False
        )

        fig_comparison.update_layout(
            height=470,
            yaxis_title="Evaluation Score",
            xaxis_title="",
            yaxis_range=[0, 1.15],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                color="#dbeafe",
                family="Inter"
            ),
            legend_title_text="Model",
            margin=dict(t=35, b=30)
        )

        st.plotly_chart(
            fig_comparison,
            use_container_width=True
        )

        st.divider()

        # DETAILED RESULTS

        show_section(
            "📋 Detailed Evaluation Results",
            "Numerical comparison of all evaluated models."
        )

        display_results = results.copy()

        for metric in metrics:

            display_results[metric] = (
                display_results[metric] * 100
            ).map(lambda x: f"{x:.2f}%")

        st.dataframe(
            display_results,
            use_container_width=True,
            hide_index=True
        )

        # SUMMARY

        st.divider()

        show_section("💡 Evaluation Summary")

        st.success(
            f"{best_model['Model']} achieved the highest test accuracy "
            f"of {best_model['Accuracy'] * 100:.2f}%."
        )

        st.info(
            "The Custom CNN and MobileNetV2 were evaluated on the same "
            "GTSRB test dataset. Accuracy alone does not capture every "
            "aspect of classification performance."
        )

    except Exception as e:

        st.error("Unable to load model evaluation results.")

        st.exception(e)


# =========================================================
# PAGE 3: ABOUT PROJECT
# =========================================================

elif page == "About Project":

    show_hero(
        "PROJECT DOCUMENTATION",
        "About TrafficSign AI",
        "An image classification system built using deep learning and computer vision."
    )

    show_section(
        "Project Overview",
        "Understanding the purpose, dataset and technologies behind the system."
    )

    st.markdown("""
    Traffic Sign Recognition AI is a deep learning-based image
    classification project designed to identify traffic signs
    from uploaded images.

    The system explores two architectures: a custom Convolutional
    Neural Network (CNN) and MobileNetV2 transfer learning.
    """)

    st.divider()

    show_section("🎯 Project Objectives")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        - Automatic traffic sign classification.
        - Image preprocessing and augmentation.
        - CNN-based image recognition.
        - Transfer learning with MobileNetV2.
        """)

    with col2:

        st.markdown("""
        - Model evaluation and comparison.
        - Classification confidence analysis.
        - Interactive prediction interface.
        - Visual analytics dashboard.
        """)

    st.divider()

    show_section("🗂️ Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        show_kpi("DATASET", "GTSRB", "German Traffic Sign Recognition Benchmark")

    with col2:
        show_kpi("CATEGORIES", "43", "Different traffic sign classes")

    with col3:
        show_kpi("TASK", "Image AI", "Multi-class classification")

    st.markdown("""
    **Dataset:** German Traffic Sign Recognition Benchmark (GTSRB)

    The dataset contains traffic sign images belonging to 43
    different categories. Images are preprocessed and resized
    before being passed to the deep learning models.
    """)

    st.divider()

    show_section("🧠 Deep Learning Architectures")

    with st.expander("1. Custom Convolutional Neural Network", expanded=True):

        st.markdown("""
        The Custom CNN is designed specifically for traffic sign
        image classification.

        **Key components:**

        - Convolutional layers for feature extraction.
        - Batch normalization for training stability.
        - Max pooling for spatial dimension reduction.
        - Dropout for regularization.
        - Dense layers for final classification.
        - Softmax output for 43 classes.

        **Test accuracy:** 98.18%
        """)

    with st.expander("2. MobileNetV2 Transfer Learning"):

        st.markdown("""
        MobileNetV2 is a pretrained lightweight convolutional
        neural network adapted for the traffic sign classification task.

        **Key components:**

        - ImageNet pretrained feature extractor.
        - Frozen pretrained base during initial training.
        - Global average pooling.
        - Dense classification head.
        - Softmax output for 43 classes.

        **Test accuracy:** 82.09%
        """)

    st.divider()

    show_section("⚙️ Technology Stack")

    technologies = [
        "Python",
        "TensorFlow",
        "Keras",
        "NumPy",
        "Pandas",
        "Plotly",
        "Streamlit",
        "Pillow",
        "Google Colab"
    ]

    cols = st.columns(3)

    for index, technology in enumerate(technologies):

        with cols[index % 3]:

            st.markdown(f"""
            <div class="info-card" style="min-height:70px; margin-bottom:12px;">
                <h4 style="color:#7dd3fc; margin:0;">
                    {technology}
                </h4>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    **Project Scope & Limitations**

    This project is an educational image-classification prototype.
    Predictions depend on image quality and similarity to the training
    dataset. It has not been validated for real-time vehicle deployment
    or safety-critical autonomous driving.
    """)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
<div class="footer">
    <b>TrafficSign AI</b><br>
    Deep Learning • Computer Vision • Image Classification<br>
    Built with Python, TensorFlow and Streamlit
</div>
""", unsafe_allow_html=True)
