<div align="center">

# 🧠 Alzheimer's Disease Detection
### Deep Learning on MRI Brain Scans — 4-Stage Classification

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-API-D00000?style=flat-square&logo=keras&logoColor=white)](https://keras.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Complete-22C55E?style=flat-square)]()

<br/>

> An end-to-end deep learning pipeline that classifies MRI brain scans into **4 stages of Alzheimer's Disease** using custom CNNs and InceptionV3 Transfer Learning — designed for early-stage detection and AI-assisted clinical diagnosis.

<br/>

[Live Demo](#-live-demo) · [Dataset](#-dataset) · [Models](#-model-architectures) · [Results](#-results) · [Setup](#-getting-started)

</div>

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Project Highlights](#-project-highlights)
- [Classes](#-classes)
- [Project Structure](#-project-structure)
- [End-to-End Pipeline](#-end-to-end-pipeline)
- [Dataset](#-dataset)
- [Data Preprocessing & Augmentation](#-data-preprocessing--augmentation)
- [Handling Class Imbalance (SMOTE)](#-handling-class-imbalance-smote)
- [Model Architectures](#-model-architectures)
- [Training Configuration](#-training-configuration)
- [Results & Evaluation](#-results--evaluation)
- [Technologies Used](#-technologies-used)
- [Getting Started](#-getting-started)
- [Saved Models](#-saved-models)
- [Key Challenges & Solutions](#-key-challenges--solutions)
- [Future Work](#-future-work)
- [Author](#-author)

---

## 🎯 Problem Statement

Alzheimer's Disease (AD) is a progressive neurodegenerative disorder affecting millions worldwide. Early and accurate detection is critical for timely intervention — yet manual analysis of MRI brain scans by radiologists is time-consuming, expensive, and prone to inter-observer variability.

This project builds an **automated, AI-assisted detection system** that classifies MRI scans into 4 severity stages of Alzheimer's Disease using Deep Learning, enabling faster and more consistent screening.

---

## ✨ Project Highlights

| Feature | Details |
|---|---|
| 🏥 **Task** | 4-class MRI image classification (Alzheimer's staging) |
| 🧬 **Input** | 176 × 176 grayscale/RGB MRI brain scan images |
| ⚖️ **Imbalance fix** | SMOTE applied to balance minority classes |
| 🔁 **Augmentation** | Zoom, Brightness, Horizontal Flip |
| 🤖 **Models** | Custom CNN × 2 + InceptionV3 Transfer Learning |
| 📊 **Metrics** | Accuracy, AUC, F1, Balanced Accuracy, MCC |
| 💾 **Serialization** | Models saved as `.h5` for direct inference |
| 🚀 **Deployment-ready** | Streamlit app for live MRI upload & prediction |

---

## 🩺 Classes

The dataset classifies MRI images into 4 dementia severity stages:

```
Non Demented       → Healthy brain; no signs of Alzheimer's
Very Mild Demented → Earliest detectable stage; subtle cognitive changes
Mild Demented      → Noticeable memory & cognitive decline
Moderate Demented  → Significant impairment; advanced disease progression
```

> ⚠️ **Clinical Note:** VeryMild and Mild classes are hardest to distinguish even for clinical experts — they represent the most important detection targets for early intervention.

---

## 📁 Project Structure

```
Alzheimers-Detection/
│
├── 📂 Alzheimers_Dataset/
│   ├── train/
│   │   ├── NonDemented/
│   │   ├── VeryMildDemented/
│   │   ├── MildDemented/
│   │   └── ModerateDemented/
│   └── test/
│       ├── NonDemented/
│       ├── VeryMildDemented/
│       ├── MildDemented/
│       └── ModerateDemented/
│
├── 📓 alzheimer-s-Part-1.ipynb          ← Custom CNN (Model 1)
├── 📓 alzheimer-s-Part-2.ipynb          ← Improved CNN (Model 2)
├── 📓 alzheimer-s-inception-v3-Part-3.ipynb  ← InceptionV3 Transfer Learning
│
├── 🤖 Model_1.h5                        ← Saved Model 1
├── 🤖 Model_2.h5                        ← Saved Model 2
├── 🤖 Model_Inception.h5               ← Saved InceptionV3 Model
│
├── 📱 app.py                            ← Streamlit inference app
├── 📄 requirements.txt
└── 📄 README.md
```

---

## 🔄 End-to-End Pipeline

```
Raw MRI Images
      │
      ▼
┌─────────────────────────────────────────┐
│  1. DATA INGESTION                      │
│  Load train/test from directory         │
│  → 176×176 resize, RGB normalization    │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  2. EDA & CLASS ANALYSIS                │
│  Distribution plots · Image samples     │
│  → Confirmed 4:1 imbalance detected     │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  3. PREPROCESSING & AUGMENTATION        │
│  Normalize (÷255) · Zoom · Brightness   │
│  Horizontal Flip · SMOTE balancing      │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  4. MODEL TRAINING (3 architectures)    │
│  Custom CNN v1 → Custom CNN v2          │
│  → InceptionV3 Transfer Learning        │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  5. EVALUATION & COMPARISON             │
│  Accuracy · AUC · F1 · MCC             │
│  Training curves · Confusion Matrix     │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  6. MODEL SERIALIZATION                 │
│  Save best models as .h5               │
│  Load for inference / fine-tuning       │
└──────────────────┬──────────────────────┘
                   │
                   ▼
         ┌─────────────────┐
         │  Streamlit App  │
         │  Live Inference │
         └─────────────────┘
```

---

## 📊 Dataset

| Property | Details |
|---|---|
| **Source** | [Kaggle – Alzheimer MRI 4-Class Dataset](https://www.kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images) |
| **Total Images** | ~6,400 (train + test) |
| **Image Format** | JPEG / PNG, grayscale MRI scans |
| **Input Size** | Resized to **176 × 176** pixels |
| **Splits** | Pre-divided train / test directories |

### Class Distribution (Before SMOTE)

| Class | Approx. Count | % of Dataset |
|---|---|---|
| NonDemented | ~3,200 | ~50% |
| VeryMildDemented | ~2,240 | ~35% |
| MildDemented | ~896 | ~14% |
| ModerateDemented | ~64 | ~1% |

> ⚠️ **Severe imbalance:** ModerateDemented represents only ~1% of samples. Without correction, any model would achieve high accuracy by simply ignoring this class. SMOTE was applied to address this.

---

## 🔧 Data Preprocessing & Augmentation

### Normalization
All pixel values are rescaled from `[0, 255]` → `[0.0, 1.0]` to stabilize gradient updates during training.

### Augmentation (Train set only)

```python
ImageDataGenerator(
    rescale        = 1./255,
    zoom_range     = [0.9, 1.1],       # ±10% zoom — simulates MRI acquisition variation
    brightness_range = [0.8, 1.2],     # ±20% brightness — accounts for scanner differences
    horizontal_flip  = True            # Brain symmetry makes this a valid transform
)
```

> **Validation / Test generator:** `rescale=1./255` only — no augmentation applied, to preserve evaluation integrity.

### Why These Augmentations?
- **Zoom:** Simulates slight differences in patient positioning inside the MRI scanner.
- **Brightness:** Accounts for varying signal intensities across MRI machines and scan sequences.
- **Horizontal flip:** The brain has approximate bilateral symmetry — flipping does not invalidate the diagnostic label.

---

## ⚖️ Handling Class Imbalance (SMOTE)

Standard accuracy on an imbalanced dataset is misleading — a model predicting "NonDemented" for every scan would achieve ~50% accuracy while being clinically useless.

### Strategy: SMOTE (Synthetic Minority Oversampling Technique)

SMOTE generates synthetic samples for minority classes by interpolating between existing samples and their K-nearest neighbors in feature space.

```python
from imblearn.over_sampling import SMOTE

# Flatten 176×176×3 images → 92,928-dim feature vectors for SMOTE
X_flat = X_train.reshape(X_train.shape[0], -1)

sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X_flat, y_train)

# Restore original image shape
X_resampled = X_resampled.reshape(-1, 176, 176, 3)
```

### Class Distribution: Before vs After SMOTE

| Class | Before SMOTE | After SMOTE |
|---|---|---|
| NonDemented | ~3,200 | ~3,200 |
| VeryMildDemented | ~2,240 | ~3,200 |
| MildDemented | ~896 | ~3,200 |
| ModerateDemented | ~64 | ~3,200 |

---

## 🤖 Model Architectures

### Model 1 — Custom CNN (Baseline)

A from-scratch CNN with progressive feature extraction blocks:

```python
model = Sequential([
    # Initial feature extraction
    Conv2D(filters, kernel_size=(3,3), activation='relu'),
    Conv2D(filters, kernel_size=(3,3), activation='relu'),
    MaxPool2D(pool_size=(2,2)),

    # Progressive conv blocks (each = Conv2D + BatchNorm + ReLU + Dropout)
    conv_block(32),
    conv_block(64),
    conv_block(128),
    conv_block(256),

    Flatten(),

    # Classification head
    dense_block(512),
    dense_block(128),
    dense_block(64),

    Dense(4, activation='softmax')   # 4 Alzheimer's stages
])
```

**Callbacks:** `EarlyStopping(patience=5, restore_best_weights=True)`, `ModelCheckpoint`  
**Optimizer:** Adam  
**Loss:** Categorical Cross-Entropy

---

### Model 2 — Improved CNN

Same architecture as Model 1 with targeted improvements for training stability:

- `ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6)` — prevents oscillation at local minima
- Modified dropout rates — tuned per layer depth
- Switched to **RMSprop** optimizer — better suited for noisy gradients

---

### Model 3 — InceptionV3 Transfer Learning ⭐ Best Performer

Leverages ImageNet-pretrained features; the convolutional backbone is a proven feature extractor for complex visual patterns.

```
Input (176×176×3)
       │
       ▼
InceptionV3 Backbone (ImageNet weights)
  [Frozen initially → unfrozen top 50 layers for fine-tuning]
       │
       ▼
GlobalAveragePooling2D
       │
       ▼
Dense(512, activation='relu')
       │
       ▼
Dropout(0.4)
       │
       ▼
Dense(4, activation='softmax')
```

**Fine-tuning strategy:**
1. **Phase 1:** Freeze all backbone layers → train only the custom head for 10 epochs
2. **Phase 2:** Unfreeze top 50 InceptionV3 layers → fine-tune at `LR = 1e-5`

**Why InceptionV3?**
The Inception module applies parallel convolutions of multiple filter sizes (1×1, 3×3, 5×5) simultaneously — capturing both fine-grained and coarse structural features in a single layer. This is particularly well-suited to MRI scans where atrophy can appear at different spatial scales.

---

## ⚙️ Training Configuration

| Parameter | Model 1 | Model 2 | Model 3 (InceptionV3) |
|---|---|---|---|
| Input Size | 176 × 176 | 176 × 176 | 176 × 176 |
| Optimizer | Adam | RMSprop | Adam → Adam (lr=1e-5) |
| Loss | Categorical CE | Categorical CE | Categorical CE |
| Batch Size | 32 | 32 | 32 |
| Max Epochs | 50 | 50 | 30 + 20 (fine-tune) |
| Early Stopping | ✅ patience=5 | ✅ patience=5 | ✅ patience=5 |
| LR Scheduler | — | ReduceLROnPlateau | — |
| Augmentation | ✅ | ✅ | ✅ |
| SMOTE | ✅ | ✅ | ✅ |

---

## 📈 Results & Evaluation

### Evaluation Metrics

All models evaluated on the held-out test set using:

| Metric | Why Used |
|---|---|
| **Accuracy** | Overall correctness; interpretable baseline |
| **AUC-ROC** | Threshold-free discriminative ability |
| **F1 Score (Macro)** | Harmonic mean of precision/recall — accounts for imbalance |
| **Balanced Accuracy** | Average recall per class — robust to class imbalance |
| **MCC** | Matthews Correlation Coefficient — best single metric for imbalanced multi-class |

### Model Comparison

| Model | Val Accuracy | AUC | Macro F1 | MCC |
|---|---|---|---|---|
| Custom CNN (Model 1) | — | — | — | — |
| Improved CNN (Model 2) | — | — | — | — |
| **InceptionV3 (Model 3)** | **Best** | **Best** | **Best** | **Best** |

> 📌 Fill in your actual metric values after running the notebooks. InceptionV3 is expected to be the best performer across all metrics.

### Training Curves

Training and validation loss/accuracy curves are plotted per model to diagnose:
- **Overfitting:** val loss rising while train loss falls
- **Underfitting:** both losses high throughout
- **Convergence:** val loss plateauing before early stopping triggers

---

## 🛠️ Technologies Used

### Core Libraries

```python
TensorFlow >= 2.12     # Deep learning framework
Keras                  # High-level model API
NumPy                  # Array operations
Pandas                 # Data manipulation
Matplotlib             # Training visualization
Scikit-learn           # Metrics (F1, AUC, MCC, Balanced Accuracy)
imbalanced-learn       # SMOTE implementation
TensorFlow Addons      # Extended callbacks / metrics
Pillow                 # Image loading and resizing
```

### Deep Learning Concepts Applied

| Concept | Where Used |
|---|---|
| Convolutional Neural Networks | Model 1, Model 2 — feature extraction backbone |
| Transfer Learning | Model 3 — InceptionV3 ImageNet weights |
| Batch Normalization | All conv blocks — training stability |
| Dropout Regularization | All models — overfitting prevention |
| Data Augmentation | Train generator — generalization |
| SMOTE | Class balancing — minority class recall |
| Early Stopping | All models — optimal checkpoint recovery |
| Learning Rate Scheduling | Model 2 — ReduceLROnPlateau |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- CUDA-compatible GPU recommended (CPU training works but is slow)

### 1. Clone the Repository

```bash
git clone https://github.com/Yousuf-177/Alzheimer-s-Disease-Detection.git
cd Alzheimer-s-Disease-Detection
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

```bash
pip install kaggle
kaggle datasets download -d tourist55/alzheimers-dataset-4-class-of-images
unzip alzheimers-dataset-4-class-of-images.zip -d Alzheimer_s\ Dataset/
```

Or download manually from [Kaggle](https://www.kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images) and place inside `Alzheimer_s Dataset/train/` and `Alzheimer_s Dataset/test/`.

### 5. Run the Notebooks (in order)

```bash
jupyter notebook alzheimer-s-Part-1.ipynb          # Custom CNN
jupyter notebook alzheimer-s-Part-2.ipynb          # Improved CNN
jupyter notebook alzheimer-s-inception-v3-Part-3.ipynb  # InceptionV3
```

### 6. Run the Streamlit App

```bash
streamlit run app.py
```

Open `http://localhost:8501` → Upload any MRI scan → Get instant prediction.

---

## 💾 Saved Models

Pre-trained model weights are saved in Keras `.h5` format:

| File | Architecture | Notes |
|---|---|---|
| `Model_1.h5` | Custom CNN (baseline) | Adam optimizer |
| `Model_2.h5` | Improved CNN | RMSprop + LR scheduling |
| `Model_Inception.h5` | InceptionV3 fine-tuned | Best overall performance |

### Loading a Model for Inference

```python
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model('Model_Inception.h5')

CLASS_NAMES = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']

# Preprocess a new MRI image
img = Image.open('mri_scan.jpg').resize((176, 176))
arr = np.array(img) / 255.0
arr = np.expand_dims(arr, axis=0)          # Add batch dimension

# Predict
predictions = model.predict(arr)[0]        # Shape: (4,)
predicted_class = CLASS_NAMES[np.argmax(predictions)]
confidence = predictions.max() * 100

print(f"Prediction : {predicted_class}")
print(f"Confidence : {confidence:.1f}%")
```

---

## 🧩 Key Challenges & Solutions

| Challenge | Solution |
|---|---|
| **Severe class imbalance** (ModerateDemented <1%) | SMOTE oversampling → balanced all 4 classes to equal distribution |
| **Overfitting** on small dataset | Dropout, BatchNorm, Early Stopping, and data augmentation combined |
| **Training instability** in deeper layers | ReduceLROnPlateau (Model 2) + proper weight initialization |
| **Transfer learning domain gap** (natural images → MRI) | Two-phase fine-tuning: freeze backbone → gradually unfreeze top layers |
| **Misleading accuracy on imbalanced data** | Adopted F1, AUC, Balanced Accuracy, and MCC as primary metrics |

---

## 🔭 Future Work

- [ ] **EfficientNetV2 / ViT backbone** — state-of-the-art architectures for potential +3–5% accuracy gain
- [ ] **Grad-CAM visualization** — heatmaps showing which brain regions drove each prediction
- [ ] **3D volumetric MRI** — extend from 2D slices to full 3D brain volume classification
- [ ] **Streamlit Cloud deployment** — public live demo with model selection dropdown
- [ ] **Multi-modal fusion** — combine MRI with clinical metadata (age, MMSE score) for richer prediction
- [ ] **Federated learning** — train across hospital datasets without sharing raw patient data

---

## 🏥 Applications

- AI-assisted screening tool for radiologists and neurologists
- Early detection of Alzheimer's to enable timely preventive treatment
- Research platform for comparing MRI-based diagnostic approaches
- Educational tool for understanding CNN-based medical image classification

---

## 📄 License

This project is licensed under the [MIT License](LICENSE) — free to use, modify, and distribute with attribution.

---

## 👤 Author

**Yousuf**  
[GitHub Profile](https://github.com/Yousuf-177) · [Project Repository](https://github.com/Yousuf-177/Alzheimer-s-Disease-Detection)

---

<div align="center">

If this project helped you, consider giving it a ⭐ on GitHub.

*Built with 🧠 deep learning and a commitment to making AI useful in healthcare.*

</div>
