import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO
from PIL import Image
import numpy as np
import json
import time
import cv2
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import os

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="SmartVision AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2ecc71;
        margin-top: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .prediction-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# GLOBAL VARIABLES - CONFIGURABLE
# ============================================================================

# Classification classes (19 classes based on your trained models)
CLASSIFICATION_CLASSES = [
    'airplane', 'car', 'bicycle','bird' , 'truck',
    'bus', 'cat', 'dog', 'horse', 'bowl', 'elephant', 
    'bottle', 'cup', 'cow', 'couch', 'chair', 'pizza', 'potted plant', 'bed'
]

# Detection classes (25 COCO classes)
DETECTION_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'truck',
    'traffic light', 'stop sign', 'bench', 'bird', 'cat', 'dog', 'horse',
    'cow', 'elephant', 'bottle', 'cup', 'bowl', 'pizza', 'cake', 'chair',
    'couch', 'bed', 'potted plant'
]

NUM_CLASSIFICATION_CLASSES = len(CLASSIFICATION_CLASSES)  
NUM_DETECTION_CLASSES = len(DETECTION_CLASSES) 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================================
# LOAD MODELS (CACHED)
# ============================================================================

@st.cache_resource
def load_classification_models():
    """Load all 4 classification models using the exact architectures used during training."""
    models_dict = {}
    loaded_models = []
    failed_models = []

    # ================================
    # 1. VGG16  (trained with custom head)
    # ================================
    try:
        if os.path.exists("vgg16_best.pth"):
            vgg = models.vgg16(weights=None)

            vgg.classifier = nn.Sequential(
                nn.Linear(512 * 7 * 7, 1024),
                nn.ReLU(True),
                nn.Dropout(0.5),
                nn.Linear(1024, NUM_CLASSIFICATION_CLASSES)
            )

            vgg.load_state_dict(torch.load("vgg16_best.pth", map_location=device, weights_only=True))
            vgg.eval()
            models_dict["VGG16"] = vgg.to(device)
            loaded_models.append("VGG16")

    except Exception as e:
        failed_models.append(f"VGG16: {str(e)}")

    # ================================
    # 2. ResNet50 (trained with custom fc)
    # ================================
    try:
        if os.path.exists("resnet50_best.pth"):
            resnet = models.resnet50(weights=None)

            resnet.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(resnet.fc.in_features, NUM_CLASSIFICATION_CLASSES)
            )

            resnet.load_state_dict(torch.load("resnet50_best.pth", map_location=device, weights_only=True))
            resnet.eval()
            models_dict["ResNet50"] = resnet.to(device)
            loaded_models.append("ResNet50")

    except Exception as e:
        failed_models.append(f"ResNet50: {str(e)}")

    # ================================
    # 3. MobileNetV2 (correct training head)
    # ================================
    try:
        if os.path.exists("mobilenetv2_best.pth"):
            mobilenet = models.mobilenet_v2(weights=None)

            mobilenet.classifier = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(mobilenet.classifier[1].in_features, NUM_CLASSIFICATION_CLASSES)
            )

            mobilenet.load_state_dict(torch.load("mobilenetv2_best.pth", map_location=device, weights_only=True))
            mobilenet.eval()
            models_dict["MobileNetV2"] = mobilenet.to(device)
            loaded_models.append("MobileNetV2")

    except Exception as e:
        failed_models.append(f"MobileNetV2: {str(e)}")

    # ================================
    # 4. EfficientNet-B0 (REAL model, correct head)
    # ================================
    try:
        if os.path.exists("efficientnetb0_best.pth"):
            efficientnet = models.efficientnet_b0(weights=None)

            in_features = efficientnet.classifier[1].in_features

            efficientnet.classifier = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(in_features, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, NUM_CLASSIFICATION_CLASSES)
            )

            efficientnet.load_state_dict(
                torch.load("efficientnetb0_best.pth", map_location=device, weights_only=True)
            )

            efficientnet.eval()
            models_dict["EfficientNetB0"] = efficientnet.to(device)
            loaded_models.append("EfficientNetB0")

    except Exception as e:
        failed_models.append(f"EfficientNetB0: {str(e)}")

    return models_dict, loaded_models, failed_models


@st.cache_resource
def load_yolo_model():
    """Load YOLO detection model - Uses 25 COCO classes"""
    try:
        # Try multiple possible paths
        possible_paths = [
            "best.pt",              # Same directory as app.py
            "../best.pt",           # Parent directory
            "./best.pt",            # Current directory explicit
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                model = YOLO(path)
                return model, f"Loaded from: {path}"
        
        return None, "Model file not found in any expected location"
    except Exception as e:
        return None, f"Error: {str(e)}"

@st.cache_resource
def load_model_results():
    """Load saved model results with safe access"""
    results = {}
    for model_name in ['vgg16', 'resnet50', 'mobilenetv2', 'efficientnetb0', 'yolo']:
        try:
            filepath = f'{model_name}_results.json'
            if os.path.exists(filepath):
                with open(filepath, 'r') as f:
                    results[model_name] = json.load(f)
        except Exception as e:
            pass
    return results

# ============================================================================
# PREPROCESSING
# ============================================================================

def preprocess_image(image):
    """Preprocess image for classification models"""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0).to(device)

# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================

def predict_classification(image, model, model_name=None):
    """Get predictions from classification model - Handles different class counts"""
    img_tensor = preprocess_image(image)
    
    start_time = time.time()
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
    inference_time = (time.time() - start_time) * 1000
    
    # Handle different number of classes for different models
    num_classes = outputs.shape[1]
    
    # Get top 5 predictions
    k = min(5, num_classes)
    top_prob, top_idx = torch.topk(probabilities, k)
    
    predictions = []
    for prob, idx in zip(top_prob[0], top_idx[0]):
        # Use classification classes, handle index out of range
        if idx < len(CLASSIFICATION_CLASSES):
            class_name = CLASSIFICATION_CLASSES[idx]
        else:
            class_name = f"Class_{idx}"
        
        predictions.append({
            'class': class_name,
            'confidence': float(prob) * 100
        })
    
    return predictions, inference_time

def predict_detection(image, model, conf_threshold=0.25):
    """Get predictions from YOLO model - Uses 25 COCO classes"""
    img_array = np.array(image)
    
    start_time = time.time()
    results = model.predict(img_array, conf=conf_threshold, verbose=False)[0]
    inference_time = (time.time() - start_time) * 1000
    
    # Draw boxes on image
    img_with_boxes = img_array.copy()
    detections = []
    
    if results.boxes is not None and len(results.boxes) > 0:
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            # Safety check for class index
            if cls < len(DETECTION_CLASSES):
                class_name = DETECTION_CLASSES[cls]
            else:
                class_name = f"Class_{cls}"
            
            # Draw rectangle
            cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name} {conf:.2f}"
            cv2.putText(img_with_boxes, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            detections.append({
                'class': class_name,
                'confidence': conf * 100,
                'bbox': [x1, y1, x2, y2]
            })
    
    return img_with_boxes, detections, inference_time

# ============================================================================
# PAGE 1: HOME
# ============================================================================

def page_home():
    st.markdown('<p class="main-header">🔍 SmartVision AI</p>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem;">Intelligent Multi-Class Object Recognition System</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🎯 Image Classification")
        st.write(f"Upload an image and get predictions from 4 CNN models on **{NUM_CLASSIFICATION_CLASSES} classes**:")
        st.write("- VGG16")
        st.write("- ResNet50")
        st.write("- MobileNetV2")
        st.write("- EfficientNetB0")
    
    with col2:
        st.markdown("### 🔍 Object Detection")
        st.write(f"Detect and locate multiple objects using YOLOv11 on **{NUM_DETECTION_CLASSES} classes**:")
        st.write("- Real-time detection")
        st.write("- Bounding box visualization")
        st.write("- Confidence scores")
        st.write("- Multi-object support")
    
    with col3:
        st.markdown("### 📊 Model Performance")
        st.write("Compare model metrics:")
        st.write("- Accuracy comparison")
        st.write("- Inference speed")
        st.write("- Precision & Recall")
        st.write("- Confusion matrices")
    
    st.markdown("---")
    
    st.markdown("### 🏆 Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        **Classification Capabilities:**
        - {NUM_CLASSIFICATION_CLASSES} object classes (ImageNet subset)
        - 4 different CNN architectures
        - Top-5 predictions with confidence
        - Side-by-side model comparison
        - Real-time inference
        """)
    
    with col2:
        st.markdown(f"""
        **Detection Capabilities:**
        - {NUM_DETECTION_CLASSES} COCO classes
        - Multi-object detection
        - Bounding box localization
        - Adjustable confidence threshold
        - Fast inference (30-50 FPS)
        """)
    
    st.markdown("---")
    
    st.markdown("### 📋 Supported Classes")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"**Classification Classes ({NUM_CLASSIFICATION_CLASSES}):**")
        st.write(", ".join(CLASSIFICATION_CLASSES))
    
    with col2:
        st.markdown(f"**Detection Classes ({NUM_DETECTION_CLASSES}):**")
        st.write(", ".join(DETECTION_CLASSES))

# ============================================================================
# PAGE 2: IMAGE CLASSIFICATION
# ============================================================================

def page_classification():
    st.markdown('<p class="main-header">🎯 Image Classification</p>', unsafe_allow_html=True)
    st.info(f"📌 Classification models trained on **{NUM_CLASSIFICATION_CLASSES} ImageNet classes**")
    
    # Load models
    models, loaded, failed = load_classification_models()
    
    # Show model status
    if loaded:
        st.success(f"✅ Loaded models: {', '.join(loaded)}")
    if failed:
        st.warning(f"⚠️ Failed to load: {', '.join(failed)}")
    
    if not models:
        st.error("❌ No classification models found! Please add model files (.pth) to the directory.")
        st.info("Expected files: vgg16_best.pth, resnet50_best.pth, mobilenetv2_best.pth, efficientnetb0_best.pth")
        return
    
    st.markdown("### Upload Image")
    uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'], key='clf_upload')
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file).convert('RGB')
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.image(image, caption='Uploaded Image', use_column_width=True)
        
        with col2:
            st.markdown("### 🔍 Model Predictions")
            
            # Predict with all models
            all_predictions = {}
            all_times = {}
            
            for model_name, model in models.items():
                with st.spinner(f'Running {model_name}...'):
                    try:
                        predictions, inf_time = predict_classification(image, model, model_name)
                        all_predictions[model_name] = predictions
                        all_times[model_name] = inf_time
                    except Exception as e:
                        st.error(f"Error with {model_name}: {str(e)}")
            
            if all_predictions:
                st.success("✅ All predictions complete!")
        
        if not all_predictions:
            return
        
        st.markdown("---")
        
        # Display predictions
        st.markdown("### 📊 Detailed Results")
        
        cols = st.columns(len(all_predictions))
        
        for idx, (model_name, predictions) in enumerate(all_predictions.items()):
            with cols[idx]:
                st.markdown(f"**{model_name}**")
                st.metric("Inference Time", f"{all_times[model_name]:.2f} ms")
                
                st.markdown(f"**Top-{len(predictions)} Predictions:**")
                for i, pred in enumerate(predictions):
                    st.markdown(f"{i+1}. **{pred['class']}**: {pred['confidence']:.2f}%")
                    st.progress(pred['confidence'] / 100)
        
        st.markdown("---")
        
        # Comparison chart
        st.markdown("### 📈 Model Comparison")
        
        # Top prediction comparison
        top_preds = {model: preds[0] for model, preds in all_predictions.items()}
        
        fig = go.Figure()
        
        for model_name, pred in top_preds.items():
            fig.add_trace(go.Bar(
                name=model_name,
                x=[model_name],
                y=[pred['confidence']],
                text=[f"{pred['class']}<br>{pred['confidence']:.1f}%"],
                textposition='auto'
            ))
        
        fig.update_layout(
            title="Top Prediction Confidence by Model",
            xaxis_title="Model",
            yaxis_title="Confidence (%)",
            showlegend=False,
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Inference time comparison
        fig_time = go.Figure(data=[
            go.Bar(
                x=list(all_times.keys()),
                y=list(all_times.values()),
                text=[f"{t:.2f} ms" for t in all_times.values()],
                textposition='auto'
            )
        ])
        
        fig_time.update_layout(
            title="Inference Time Comparison",
            xaxis_title="Model",
            yaxis_title="Time (ms)",
            height=400
        )
        
        st.plotly_chart(fig_time, use_container_width=True)

# ============================================================================
# PAGE 3: OBJECT DETECTION
# ============================================================================

def page_detection():
    st.markdown('<p class="main-header">🔍 Object Detection</p>', unsafe_allow_html=True)
    st.info(f"📌 YOLO model trained on **{NUM_DETECTION_CLASSES} COCO classes**")
    
    # Load YOLO model
    yolo_model, status = load_yolo_model()
    
    if yolo_model is None:
        st.error(f"❌ YOLO model not found!")
        st.info(f"Status: {status}")
        st.info("Expected: best.pt in same folder as app.py or its parent")
        return
    else:
        st.success(f"✅ YOLO model {status}")
    
    st.markdown("### Upload Image")
    uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'], key='det_upload')
    
    conf_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        
        st.markdown("### 📸 Original Image")
        st.image(image, use_column_width=True)
        
        with st.spinner('Detecting objects...'):
            try:
                img_with_boxes, detections, inf_time = predict_detection(
                    image, yolo_model, conf_threshold
                )
            except Exception as e:
                st.error(f"Detection error: {str(e)}")
                return
        
        st.markdown("---")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("### 🎯 Detection Results")
            st.image(img_with_boxes, use_column_width=True)
        
        with col2:
            st.markdown("### 📊 Statistics")
            st.metric("Objects Detected", len(detections))
            st.metric("Inference Time", f"{inf_time:.2f} ms")
            if inf_time > 0:
                st.metric("FPS", f"{1000/inf_time:.1f}")
        
        st.markdown("---")
        
        if detections:
            st.markdown("### 📋 Detected Objects")
            
            df_detections = pd.DataFrame([
                {
                    'Object': d['class'],
                    'Confidence': f"{d['confidence']:.2f}%",
                    'Bounding Box': f"({d['bbox'][0]}, {d['bbox'][1]}) → ({d['bbox'][2]}, {d['bbox'][3]})"
                }
                for d in detections
            ])
            
            st.dataframe(df_detections, use_container_width=True)
            
            # Class histogram
            class_counts = {}
            for d in detections:
                class_counts[d['class']] = class_counts.get(d['class'], 0) + 1
            
            fig = px.bar(
                x=list(class_counts.keys()),
                y=list(class_counts.values()),
                labels={'x': 'Class', 'y': 'Count'},
                title='Detected Objects Distribution'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        else:
            st.warning("No objects detected. Try lowering the confidence threshold.")


# ============================================================================
# PAGE 4: MODEL PERFORMANCE
# ============================================================================

def page_performance():
    st.markdown('<p class="main-header">📊 Model Performance</p>', unsafe_allow_html=True)
    
    # Load results
    results = load_model_results()
    
    if not results:
        st.warning("⚠️ No model results found!")
        st.info("Train your models and save results as JSON files (vgg16_results.json, resnet50_results.json, etc.)")
        return
    
    st.markdown(f"### 🏆 Classification Models Comparison ({NUM_CLASSIFICATION_CLASSES} Classes)")
    
    # Prepare data with safe access
    clf_results = []
    for model_name in ['vgg16', 'resnet50', 'mobilenetv2', 'efficientnetb0']:
        if model_name in results:
            r = results[model_name]
            clf_results.append({
                'Model': r.get('model', model_name.upper()),
                'Accuracy (%)': r.get('test_accuracy', r.get('accuracy', 0)),
                'Inference Time (ms)': r.get('inference_time_ms', r.get('inference_time', 0)),
                'Precision (%)': r.get('precision', 0),
                'Recall (%)': r.get('recall', 0),
                'F1-Score (%)': r.get('f1_score', r.get('f1', 0))
            })
    
    if clf_results:
        df_clf = pd.DataFrame(clf_results)
        
        # Display table
        st.dataframe(df_clf, use_container_width=True)
        
        # Metrics visualization
        col1, col2 = st.columns(2)
        
        with col1:
            fig_acc = px.bar(
                df_clf,
                x='Model',
                y='Accuracy (%)',
                title='Model Accuracy Comparison',
                color='Accuracy (%)',
                color_continuous_scale='Blues'
            )
            st.plotly_chart(fig_acc, use_container_width=True)
        
        with col2:
            fig_time = px.bar(
                df_clf,
                x='Model',
                y='Inference Time (ms)',
                title='Inference Speed Comparison',
                color='Inference Time (ms)',
                color_continuous_scale='Reds'
            )
            st.plotly_chart(fig_time, use_container_width=True)
        
        # Multi-metric comparison
        fig_multi = go.Figure()
        
        for metric in ['Accuracy (%)', 'Precision (%)', 'Recall (%)', 'F1-Score (%)']:
            fig_multi.add_trace(go.Bar(
                name=metric,
                x=df_clf['Model'],
                y=df_clf[metric]
            ))
        
        fig_multi.update_layout(
            title='All Metrics Comparison',
            xaxis_title='Model',
            yaxis_title='Score (%)',
            barmode='group',
            height=500
        )
        
        st.plotly_chart(fig_multi, use_container_width=True)
    
    st.markdown("---")
    
    # YOLO results
    if 'yolo' in results:
        st.markdown(f"### 🎯 YOLOv11 Detection Performance ({NUM_DETECTION_CLASSES} Classes)")
        
        yolo_data = results['yolo']
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("mAP@0.5", f"{yolo_data.get('mAP_50', yolo_data.get('map50', 0)):.4f}")
        
        with col2:
            st.metric("mAP@0.5:0.95", f"{yolo_data.get('mAP_50_95', yolo_data.get('map', 0)):.4f}")
        
        with col3:
            st.metric("Precision", f"{yolo_data.get('precision', 0):.4f}")
        
        with col4:
            st.metric("Recall", f"{yolo_data.get('recall', 0):.4f}")
        
        col5, col6 = st.columns(2)
        
        with col5:
            st.metric("F1-Score", f"{yolo_data.get('f1_score', yolo_data.get('f1', 0)):.4f}")
        
        with col6:
            st.metric("FPS", f"{yolo_data.get('fps', 0):.2f}")

# ============================================================================
# PAGE 5: ABOUT
# ============================================================================

def page_about():
    st.markdown('<p class="main-header">ℹ️ About SmartVision AI</p>', unsafe_allow_html=True)
    
    st.markdown(f"""
    ### 🎯 Project Overview
    
    SmartVision AI is an intelligent multi-class object recognition system that combines:
    - **Image Classification** using 4 state-of-the-art CNN architectures ({NUM_CLASSIFICATION_CLASSES} classes)
    - **Object Detection** using YOLOv11 ({NUM_DETECTION_CLASSES} classes)
    - **Comparative Analysis** of different model architectures
    
    ### 📊 Dataset Information
    
    **Classification Dataset:**
    - **Source**: ImageNet subset
    - **Classes**: {NUM_CLASSIFICATION_CLASSES} classes (overlap with COCO)
    - **Classes**: {', '.join(CLASSIFICATION_CLASSES[:5])}... (and more)
    
    **Detection Dataset:**
    - **Source**: COCO (Common Objects in Context) 2017
    - **Classes**: {NUM_DETECTION_CLASSES} carefully selected categories
    - **Total Images**: 2,500 (100 per class)
    - **Split**: 70% Train / 15% Val / 15% Test
    
    ### 🏗️ Model Architectures
    
    **Classification Models (trained on {NUM_CLASSIFICATION_CLASSES} classes):**
    1. **VGG16**: Deep CNN with 16 layers
    2. **ResNet50**: Residual network with skip connections
    3. **MobileNetV2**: Lightweight model for mobile devices
    4. **EfficientNetB0**: Compound scaling for optimal efficiency
    
    **Detection Model (trained on {NUM_DETECTION_CLASSES} classes):**
    - **YOLOv11**: State-of-the-art real-time object detection
    
    ### 🛠️ Technical Stack
    
    - **Framework**: PyTorch
    - **Detection**: Ultralytics YOLO
    - **Web App**: Streamlit
    - **Visualization**: Plotly
    - **Image Processing**: OpenCV, PIL
    
    ### 📈 Key Features
    
    - Transfer learning from ImageNet
    - Data augmentation for better generalization
    - Real-time inference
    - Interactive web interface
    - Comprehensive model comparison
    - Adjustable confidence threshold
    - Dual class system (Classification: {NUM_CLASSIFICATION_CLASSES}, Detection: {NUM_DETECTION_CLASSES})
    
    ### 👨‍💻 Developer Information
    
    **Project**: SmartVision AI  
    **Type**: Computer Vision Capstone Project  
    **Framework**: PyTorch + Streamlit  
    **Deployment**: Hugging Face Spaces
    
    ### 📝 License
    
    This project is developed for educational purposes.
    
    ---
    
    ### 🔧 System Information
    
    **Device**: {device.type.upper()}  
    **PyTorch Version**: {torch.__version__}  
    **CUDA Available**: {torch.cuda.is_available()}  
    **Classification Classes**: {NUM_CLASSIFICATION_CLASSES}  
    **Detection Classes**: {NUM_DETECTION_CLASSES}
    """)

# ============================================================================
# MAIN APP
# ============================================================================



def main():
    # Sidebar navigation
    st.sidebar.title("🔍 SmartVision AI")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigation",
        ["🏠 Home", "🎯 Classification", "🔍 Detection", "📊 Performance", "ℹ️ About"]
    )
    
    st.sidebar.markdown("---")
    
    # System info in sidebar
    st.sidebar.markdown("### 📋 System Info")
    st.sidebar.info(f"**Device**: {device.type.upper()}")
    st.sidebar.info(f"**Classification**: {NUM_CLASSIFICATION_CLASSES} classes")
    st.sidebar.info(f"**Detection**: {NUM_DETECTION_CLASSES} classes")
    
    # Check model availability
    models, loaded, failed = load_classification_models()
    yolo_model, yolo_status = load_yolo_model()
    
    st.sidebar.markdown("### 🤖 Models Status")
    if loaded:
        st.sidebar.success(f"✅ CNN: {len(loaded)}/4")
    else:
        st.sidebar.error("❌ CNN: 0/4")
    
    if yolo_model:
        st.sidebar.success("✅ YOLO: Ready")
    else:
        st.sidebar.error("❌ YOLO: Not found")
    
    # Route to pages
    if page == "🏠 Home":
        page_home()
    elif page == "🎯 Classification":
        page_classification()
    elif page == "🔍 Detection":
        page_detection()
    elif page == "📊 Performance":
        page_performance()
    elif page == "ℹ️ About":
        page_about()

if __name__ == "__main__":
    main()