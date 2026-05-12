# Alzheimer’s Disease Detection using Deep Learning on MRI Images

A Deep Learning based project for detecting different stages of Alzheimer’s Disease from MRI brain scans.  
The project uses both a custom CNN architecture and Transfer Learning with InceptionV3 to classify MRI images into 4 categories.

---

# Classes
- Non Demented
- Very Mild Demented
- Mild Demented
- Moderate Demented

---

# Project Structure

```bash
Alzheimers-Detection/
│
├── Alzheimers_Dataset/
│   ├── train/
│   └── test/
│
├── alzheimer-s-Part-1.ipynb
├── alzheimer-s-Part-2.ipynb
├── alzheimer-s-inception-v3-Part-3.ipynb
│
└── README.md
```

---

# Project Workflow

## 1. Data Preprocessing
- MRI images resized to **176 × 176**
- Pixel normalization using `ImageDataGenerator`
- Data augmentation applied:
  - Zoom
  - Brightness adjustment
  - Horizontal flipping

## 2. Handling Class Imbalance
The dataset contains imbalance among Alzheimer classes.

To solve this:
- SMOTE (Synthetic Minority Oversampling Technique) was applied
- Synthetic samples generated for minority classes
- Improved balanced learning and model performance

### Class Distribution Before Balancing
![Class Distribution](https://github.com/user-attachments/assets/373d5a60-e45b-4448-b18e-e1347d649cb4)

### Class Distribution After Applying SMOTE
![SMOTE Distribution](https://github.com/user-attachments/assets/1dc14b63-4cd3-4a38-b1b3-c845fbe4d0a7)

---

# Model Training

Three different models were trained:

## Model 1 – Custom CNN
- Multiple convolution blocks
- Batch normalization
- Dropout regularization
- Early stopping callback

## Model 2 – Improved CNN
- Learning rate reduction on plateau
- Modified dropout configuration
- Improved training stability

## Model 3 – InceptionV3 Transfer Learning
- Pretrained InceptionV3 used as feature extractor
- Added custom dense layers
- Fine-tuned for MRI image classification

---

# Technologies Used

## Libraries
```python
TensorFlow
Keras
NumPy
Pandas
Matplotlib
Scikit-learn
Imbalanced-learn (SMOTE)
TensorFlow Addons
```

## Deep Learning Concepts
- CNN (Convolutional Neural Networks)
- Transfer Learning
- Data Augmentation
- Batch Normalization
- Dropout Regularization
- Early Stopping
- Learning Rate Scheduling

---

# Dataset Information

The dataset contains MRI images divided into 4 classes:

| Class | Description |
|---|---|
| NonDemented | Healthy brain MRI |
| VeryMildDemented | Very early Alzheimer stage |
| MildDemented | Mild Alzheimer stage |
| ModerateDemented | Advanced Alzheimer stage |

---

# Sample MRI Images

![MRI Samples](https://github.com/Gaurav-Van/Data_Science__Machine_Learning-Projects/assets/50765800/7d1521eb-1394-4b03-87de-39a7c64c5cda)

---

# Custom CNN Architecture

```python
model = Sequential([
    Conv2D(),
    Conv2D(),
    MaxPool2D(),

    conv_block(32),
    conv_block(64),
    conv_block(128),
    conv_block(256),

    Flatten(),

    dense_block(512),
    dense_block(128),
    dense_block(64),

    Dense(4, activation='softmax')
])
```

---

# Training Configuration

## Data Augmentation
```python
ImageDataGenerator(
    rescale=1./255,
    zoom_range=[0.9, 1.1],
    brightness_range=[0.8, 1.2],
    horizontal_flip=True
)
```

## Optimizers Used
- Adam
- RMSprop

## Evaluation Metrics
- Accuracy
- AUC Score
- F1 Score
- Balanced Accuracy Score
- Matthews Correlation Coefficient (MCC)

---

# Model Performance

## Training Graphs
![Training Metrics](https://github.com/Gaurav-Van/Data_Science__Machine_Learning-Projects/assets/50765800/2b37330c-ad24-4a16-9cdb-5eb18c0cf881)

## InceptionV3 Training Performance
![Inception Results](https://github.com/Gaurav-Van/Data_Science__Machine_Learning-Projects/assets/50765800/a6d1201f-add4-46b5-9e68-1ce56b50ec48)

---

# Results

## Key Achievements
- Successfully classified MRI scans into 4 Alzheimer stages
- Reduced class imbalance using SMOTE
- Compared Custom CNN and Transfer Learning approaches
- Achieved strong validation and testing performance
- Improved model robustness using augmentation and callbacks

---

# Saved Models

```bash
Model Model_1.h5
Model Model_2.h5
Model Model_Inception.h5
```

These models can be directly loaded for inference or further fine-tuning.

---

# How to Run

## 1. Clone Repository

```bash
git clone <your-repository-link>
cd Alzheimers-Detection
```

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## 3. Run Notebooks

Execute notebooks in sequence:

```bash
alzheimer-s-Part-1.ipynb
alzheimer-s-Part-2.ipynb
alzheimer-s-inception-v3-Part-3.ipynb
```

---


# Applications
- Medical image classification
- Alzheimer screening systems
- AI-assisted healthcare diagnosis
- Neurodegenerative disease research



# Conclusion

This project demonstrates how Deep Learning and Transfer Learning can be applied to MRI brain scans for Alzheimer’s Disease detection.  