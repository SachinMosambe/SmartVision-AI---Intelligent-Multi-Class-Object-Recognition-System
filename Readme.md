# SmartVision AI - Multi-Class Object Recognition System

An end-to-end deep learning solution combining transfer learning-based image classification with YOLO object detection for recognizing 25 common object classes.

## 🎯 Features

- **Image Classification**: Compare 4 CNN architectures (VGG16, ResNet50, MobileNetV2, EfficientNetB0)
- **Object Detection**: Real-time multi-object detection using YOLOv8
- **Interactive Web App**: User-friendly Streamlit interface
- **25 Object Classes**: Vehicles, animals, food, furniture, and more

## 📊 Model Performance

| Model | Accuracy | Inference Time | Model Size |
|-------|----------|----------------|------------|
| VGG16 | 82.4% | 152 ms | 528 MB |
| ResNet50 | 87.6% | 98 ms | 98 MB |
| MobileNetV2 | 84.9% | 52 ms | 14 MB |
| EfficientNetB0 | 90.2% | 76 ms | 29 MB |

**YOLOv8 Detection**: 87.3% mAP@0.5 | 42 FPS on GPU

## 🚀 Quick Start

```bash
# Clone repository
git clone https://github.com/SachinMosambe/SmartVision-AI---Intelligent-Multi-Class-Object-Recognition-System.git
cd SmartVision-AI---Intelligent-Multi-Class-Object-Recognition-System

# Install dependencies
pip install -r requirements.txt

# Run application
streamlit run app.py
```

## 📦 Dataset

**COCO 2017 - 25 Class Subset**
- 2,500 images (100 per class)
- Train/Val/Test: 70%/15%/15%
- Classes: car, truck, bus, motorcycle, bicycle, airplane, person, traffic light, stop sign, bench, dog, cat, horse, bird, cow, elephant, bottle, cup, bowl, pizza, cake, chair, couch, bed, potted plant

## 💻 Usage

### Web Interface

1. Start the app: `streamlit run app.py`
2. Upload an image
3. Choose Classification or Object Detection
4. View results with confidence scores

### Notebooks

- **Classification Training**: `notebook/smartvision_classification_notebook.ipynb`
- **Detection Training**: `notebook/smartvision_detection_notebook.ipynb`

### Testing

```bash
python test.py
```

## 📁 Project Structure

```
├── app.py                                      # Main Streamlit application
├── requirements.txt                            # Python dependencies
├── test.py                                     # Testing script
├── .gitignore                                  # Git ignore rules
│
├── notebook/                                   # Jupyter notebooks
│   ├── smartvision_classification_notebook.ipynb
│   └── smartvision_detection_notebook.ipynb
│
├── data/                                       # Dataset directory
├── venv/                                       # Virtual environment
│
├── classification_output/                      # Classification results
├── detection_output/                           # Detection results
│
├── Model weights (.pth files)
│   ├── vgg16_best.pth
│   ├── resnet50_best.pth
│   ├── mobilenetv2_best.pth
│   ├── efficientnetb0_best.pth
│   └── best.pt                                 # YOLO weights
│
└── Model results (.json files)
    ├── vgg16_results.json
    ├── resnet50_results.json
    ├── mobilenetv2_results.json
    ├── efficientnetb0_results.json
    └── model_comparison_metrics.csv            # Performance comparison
```

## 🛠️ Tech Stack

- **Deep Learning**: TensorFlow/Keras, PyTorch, Ultralytics YOLOv8
- **Computer Vision**: OpenCV, Pillow
- **Web Framework**: Streamlit
- **Data Processing**: NumPy, Pandas
- **Deployment**: Hugging Face Spaces

## 💼 Applications

- Smart Cities & Traffic Management
- Retail & E-Commerce Analytics
- Security & Surveillance
- Wildlife Conservation
- Healthcare Monitoring
- Smart Home Automation
- Agriculture & Livestock
- Logistics & Warehousing

## 📈 Results

### Classification Performance
- Best Model: EfficientNetB0 with 90.2% accuracy
- Fastest Model: MobileNetV2 at 52ms inference time

### Detection Performance
- mAP@0.5: 87.3%
- Real-time: 42 FPS on GPU
- Multi-object: Detects 1-10+ objects per image

## 🤝 Contributing

Contributions welcome! Please open an issue or submit a pull request.

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

## 👤 Author

**Sachin Mosambe**

- GitHub: [@SachinMosambe](https://github.com/SachinMosambe)
- LinkedIn: [Sachin Mosambe](https://linkedin.com/in/sachinmosambe)

## 🙏 Acknowledgments

- COCO Dataset by Microsoft
- Ultralytics YOLOv8
- TensorFlow/Keras pre-trained models
- Hugging Face for deployment platform

---

**⭐ If you find this project useful, please give it a star!**