# Plant Disease Detection — A Robust & Interpretable Vision Classifier  
**ResNet50 + Custom CNN · Clean Splits · Ablations · Uncertainty · Domain Shift · Grad-CAM · Integrated Gradients · TorchScript Export**

This repository contains a complete, research-oriented pipeline for plant disease classification using deep learning.  
The project focuses not only on high accuracy, but also on **robust evaluation**, **interpretability**, **uncertainty estimation**, and **reproducible engineering practices**—the aspects typically expected in strong MS CS / ML application portfolios.

---

## 🚀 Project Highlights

### **1. Leak-Free Dataset Handling**
- Automatic dataset discovery.
- Strict train/validation split with **filename-level leakage checks**.
- Script saves `split_integrity.txt` proving no overlap.

### **2. Two Complementary Models**
- **CustomCNN** – lightweight baseline.
- **ResNet50 (Transfer Learning)** – freeze → fine-tune schedule.

### **3. Modern Training Features**
- AMP (Mixed Precision) on GPU.
- Checkpointing with best-epoch tracking.
- Learning rate scheduling (ReduceLROnPlateau).

### **4. Evaluations Beyond Accuracy**
Outputs across the entire pipeline include:
- Accuracy  
- Precision / Recall  
- **Macro F1**, **Micro F1**, **Weighted F1**  
- Per-class metrics  
- Normalized confusion matrices  
- Full classification report (`sklearn`)

All stored in:
eval_summary.json
resnet_history.json


### **5. Ablation Studies**
Small but meaningful ablations:
- Augmentation vs no augmentation  
- Frozen vs fully fine-tuned backbone  
- Effect of few-epoch training  
Saved in:  
`ablation_quick.csv`

### **6. Domain-Shift Testing**
Model evaluated under:
- Blur
- Color jitter
- Sharpness shifts
- 30° rotations

Results saved in:  
`shift_results.json`

### **7. Uncertainty & Calibration**
- **MC-Dropout** entropy estimates  
- **ECE (Expected Calibration Error)**  

Saved in:
`uncertainty_stats.json`

### **8. Model Interpretability**
Two complementary attribution methods:
- **Grad-CAM**
- **Integrated Gradients**

Outputs saved as visualization images for reports.

### **9. Deployment-Ready Exports**
- TorchScript (`.pt`) for PyTorch mobile / C++  
- Optional ONNX (`.onnx`) export  
- TFLite conversion guarded (avoids Colab failures)

Artifacts saved in:
custom_cnn_script.pt
resnet50_script.pt

### **10. Engineering Best Practices**
- Deterministic seeds  
- Lightweight, safe setup (no numpy-breaking installs)  
- All metadata saved in:  
  `run_summary.json`

---

## Project Structure

plant-disease-detection-robust-vision-classifier/
│
├── train.py                    # Training pipeline
├── eval.py                     # Full evaluation suite
├── export.py                   # TorchScript + ONNX exporters
├── requirements.txt
│
├── notebooks/
│   └── full_project.ipynb      # Colab-ready notebook version
│
├── data/
│   └── ... (optional local data)
│
├── artifacts/                  # created automatically
│   ├── custom_cnn_best.pth
│   ├── resnet50_best.pth
│   ├── *.json                  # metrics, uncertainty, history
│   ├── *.pt                    # TorchScript models
│   └── *.onnx                  # optional export
│
└── README.md

### Dataset
https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset


## Installation

Clone the repo:

git clone https://github.com/<sanahshrivastav>/plant-disease-detection-robust-vision-classifier.git
cd plant-disease-detection-robust-vision-classifier
pip install -r requirements.txt
