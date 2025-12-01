# Brain Tumor MRI Classification with Grad-CAM Visualization and Segmentation

![Brain Tumor MRI Classification with Grad-CAM Visualization and Segmentation](brain-tumor-classifier.png)

## Table of Contents
1. [Introduction](#introduction)
2. [Dataset](#dataset)
3. [Preprocessing](#preprocessing)
4. [Model Architecture & Training](#model-architecture--training)
5. [Evaluation Metrics](#evaluation-metrics)
6. [Grad-CAM Explainability](#grad-cam-explainability)
7. [Inference Pipeline](#inference-pipeline)
8. [Results](#results)
9. [Usage](#usage)
10. [Download Model](#download-model)

---

## Introduction
Brain tumors are abnormal growths of cells in the brain or central nervous system. Early detection and classification are crucial for treatment planning.  

This project implements **automatic brain tumor classification** using MRI images with:
- High accuracy (~98% test accuracy)
- Visual explainability via **Grad-CAM**
- Optional segmentation overlays

The goal is to assist radiologists and improve AI trustworthiness in medical imaging.

---

## Dataset
We used the **Brain Tumor MRI Dataset**, which contains MRI images categorized into four classes:

1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary Tumor

The dataset is split into:
- **Training set**: Model learning
- **Validation set**: Monitor training
- **Testing set**: Final evaluation

---

## Preprocessing
Steps performed before training:

- Resize images to **224x224** pixels
- Normalize pixel values to **[0, 1]**
- Apply data augmentation:
  - Random rotation
  - Horizontal & vertical flips
  - Zoom and shift
- Convert labels to **categorical encoding** (4 classes)
- Ensure balanced train/test split

---

## Model Architecture & Training
We used **Transfer Learning** with a pre-trained CNN (**EfficientNetB0**) and added custom layers:

1. **Base model**: EfficientNetB0 (pre-trained on ImageNet)
2. **Top layers**:
   - Conv2D layer for segmentation
   - Global Average Pooling
   - Dense layer with softmax activation (4 classes)
3. **Loss function**: `categorical_crossentropy`
4. **Optimizer**: Adam with learning rate scheduling
5. **Metrics**: Accuracy

### Training Strategy
- **Stage 1:** Train top layers (base frozen) for 5 epochs
- **Stage 2:** Fine-tune last 10 layers of base model with lower learning rate for 6 epochs
- **Result:** ~98% accuracy on test set

---

## Evaluation Metrics
- **Accuracy**: Overall correctness
- **Precision, Recall, F1-score**: Class-wise performance
- **Confusion Matrix**: Detect class misclassifications
- **ROC Curve**: Multi-class performance visualization

Example after fine-tuning:

| Class        | Precision | Recall | F1-Score | Support |
|--------------|-----------|--------|----------|---------|
| Glioma       | 0.98      | 0.95   | 0.96     | 300     |
| Meningioma   | 0.96      | 0.97   | 0.96     | 306     |
| No Tumor     | 1.00      | 1.00   | 1.00     | 405     |
| Pituitary    | 1.00      | 1.00   | 1.00     | 300     |

---

## Grad-CAM Explainability
Grad-CAM highlights regions in MRI images that contributed most to the model’s decision:

- Heatmaps overlayed on original MRI scans
- Confidence scores displayed for predicted classes
- Bar plots of probabilities for all classes
- Supports transparency and trust in AI predictions

---

## Inference Pipeline
1. Upload an MRI image
2. Model predicts tumor type and confidence score
3. Generate Grad-CAM heatmap overlay
4. Display:
   - Original image
   - Grad-CAM overlay
   - Prediction probability bar plot

---

## Results
- **Test Accuracy:** 98%
- **Balanced performance** across all classes
- Grad-CAM heatmaps accurately highlight tumor regions
- Good generalization across varied MRI scans

---

## Usage

```python
from tensorflow import keras
from gradcam_utils import display_gradcam_with_barplot

# Load trained model
model = keras.models.load_model("brain_tumor_model.h5")

# Visualize Grad-CAM and prediction for an image
display_gradcam_with_barplot("path_to_mri_image.jpg")
