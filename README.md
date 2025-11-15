# Plant Disease Detection: A Robust & Interpretable Vision Classifier
**ResNet50 + Custom CNN · Clean Splits · Ablations · Uncertainty · Domain Shift · Grad-CAM · Integrated Gradients · TorchScript Export**



A comprehensive deep learning pipeline for classifying plant diseases using the **PlantVillage dataset**, focusing on **leak-free data handling**, **model comparison**, **robust evaluation**, and **model interpretability (XAI)** for agricultural deployment.

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-red?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](https://opensource.org/licenses/MIT)

---

## Key Features & Methodology

This project goes beyond simple accuracy to build a production-ready classifier, leveraging state-of-the-art techniques.

### 1. Robustness & Model Comparison

* **Complementary Models:** Trains a **Custom CNN** (as a lightweight baseline) and a powerful **ResNet50** (using a sophisticated transfer learning schedule: initial freeze followed by fine-tuning).
* **Ablation Studies:** Quantifies the impact of core techniques (data augmentation, fine-tuning) on performance. Results are summarized in `ablation_quick.csv`.
* **Domain Shift Testing:** Evaluates model reliability under real-world image distortions (blur, color jitter, rotation) to assess generalization.

### 2. Leak-Free Data Handling

* **Rigorous Splitting:** Implements a strict, **filename-level train/validation split** with automated checks to guarantee no data leakage, ensuring honest performance metrics.
* **Integrity Check:** A `split_integrity.txt` artifact confirms zero overlap between the training and validation sets.

### 3. Advanced Evaluation (XAI & Uncertainty)

* **Comprehensive Metrics:** Outputs go beyond simple accuracy, providing **Macro F1**, **Micro F1**, **Weighted F1**, and **Per-class metrics** via a full `sklearn` classification report.
* **Interpretability (XAI):** Uses two leading attribution methods to visualize model decision-making:
    * **Grad-CAM:** Generates heatmaps to show *where* the model looks (e.g., the specific disease lesion).
    * **Integrated Gradients:** Provides feature importance scores for finer-grained analysis.
* **Uncertainty & Calibration:** Measures model confidence using **MC-Dropout entropy estimates** and **Expected Calibration Error (ECE)**, crucial for safety and reliability.

### 4. Deployment-Ready Artifacts

* **Optimized Export:** Exports the best-performing models to **TorchScript (`.pt`)** for seamless integration into C++ or mobile (PyTorch Mobile) environments.
* **Engineering Standards:** Uses **Automatic Mixed Precision (AMP)** for faster training on GPU and employs deterministic seeds for reproducible results.

---

## Getting Started

The recommended way to run the project is using the provided **Colab Notebook**, which handles all dependencies and environment setup automatically.

### A. Run via Google Colab (Recommended)

1.  Open the notebook: `notebooks/full_project.ipynb` in Google Colab.
2.  Set the runtime to **GPU** (Runtime -> Change runtime type -> T4 GPU).
3.  Follow the instructions in the notebook to set your Kaggle credentials.
4.  Run the cells sequentially to download data, train both models, run ablations, and generate all final reports/artifacts.

### B. Local Installation (For Development)

1.  **Clone the Repository:**

https://github.com/sanahshrivastav/plant-disease-detection-robust-vision-classifier.git
git@github.com:sanahshrivastav/plant-disease-detection-robust-vision-classifier.git
gh repo clone sanahshrivastav/plant-disease-detection-robust-vision-classifier


3.  **Install Dependencies:**
   
    pip install -r requirements.txt
    ```

4.  **Run the Pipeline:**
    * First, manually download and place the dataset (see **Dataset** section).
    * Execute the main scripts:
    ```
    # Train and evaluate models (CustomCNN and ResNet50)
    python train.py
    
    # Run full evaluation, ablations, and uncertainty tests
    python eval.py
    
    # Export models to TorchScript
    python export.py
    ```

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

---

## 📊 Key Results Summary

The **ResNet50** model, utilizing the Freeze → Fine-tune schedule and image augmentation, achieved the highest performance.

| Model | Training Config | Validation Accuracy | Macro F1 Score | Validation Loss |
| :--- | :--- | :--- | :--- | :--- |
| **ResNet50** | **Augmented & Fine-tuned** | **96.91%** | **0.9669** | 0.1065 |
| ResNet50 | Augmented, Frozen Backbone | 96.25% | 0.9591 | N/A |
| Custom CNN | Augmented & Trained | 93.29% | 0.9271 | 0.2317 |



## 💾 Dataset

This project uses the **New Plant Diseases Dataset**.

* **Source:** [Kaggle Dataset Link](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
* **Content:** Contains over 87,000 images across 38 classes of plant leaves (26 plant species with various disease and healthy categories).
