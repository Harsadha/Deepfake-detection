
# Deepfake Detection using Swin Transformer

## 1. Introduction

This project focuses on detecting manipulated (deepfake) facial images using deep learning. With the increasing availability of synthetic media, identifying fake content has become critical for ensuring digital authenticity.

The system uses a **transformer-based architecture (Swin Transformer)** to classify images as **real or fake**, supported by a robust preprocessing pipeline for high-quality face extraction.

---

## 2. Dataset Description

**Dataset used:** FaceForensics++
**Raw dataset size:** ~1TB

To make processing feasible:

* Compression used: **c40**
* Reduced dataset size:

  * **253 MB (real)**
  * **253 MB (fake)**

**Total videos used:**

* 2000 videos

  * 1000 real
  * 1000 fake

**Each video duration:** ~20 seconds

---

## 3. Data Preprocessing Pipeline

### 3.1 Frame Extraction

Frames were extracted using OpenCV with a **uniform sampling strategy** to reduce redundancy.

Instead of extracting every frame:

* Frames per video: **15**
* Formula used:

```python
frame_interval = total_frames / frames_to_extract
```

**Total frames generated:**

```
2000 × 15 = 30,000 frames
```

---

### 3.2 Face Detection and Cropping

**Technique used:** BlazeFace (MediaPipe Face Detector)

BlazeFace is a **lightweight deep learning-based face detection model**, optimized for speed and real-time applications.

#### Why BlazeFace?

* Faster than heavy models (e.g., RetinaFace)
* More robust than Haar Cascade
* Handles pose, lighting, and occlusion better
* Suitable for large-scale datasets

---

### Face Extraction Pipeline

For each frame:

1. Convert image from **BGR → RGB**
2. Pass image to **BlazeFace detector**
3. Detect all faces
4. Select the **largest face**
5. Extract bounding box
6. Add **20% padding**
7. Crop face
8. Resize to **224 × 224**
9. Save as `.jpg`

---

### Processing Results

**REAL:**

```
Total frames: 15000
Faces saved: 14822
Frames discarded: 178
```

**FAKE:**

```
Total frames: 15000
Faces saved: 14692
Frames discarded: 308
```

---

### Output Format

* Images saved as `.jpg`
* Final dataset: **cropped face images only**

---

### 3.3 Dataset Index Creation

A CSV file was created to map:

* Image path
* Label
* Dataset source

**Example:**

```csv
image_path,label,dataset_source
faces/real/video1/frame001.jpg,0,faceforensics
```

**Label Encoding:**

* `0 → Real`
* `1 → Fake`

Saved as:

```
index.csv
```

---

### 3.4 Dataset Shuffling

Dataset shuffled using:

```python
pandas.sample(frac=1)
```

**Purpose:**

* Remove ordering bias
* Ensure randomness
* Prevent sequence-based learning

---

### 3.5 Train / Validation / Test Split

**Technique:** Stratified sampling (Scikit-learn)

**Why stratification?**

Ensures equal distribution of:

```
Real vs Fake
```

**Split:**

| Dataset    | Percentage |
| ---------- | ---------- |
| Training   | 70%        |
| Validation | 15%        |
| Test       | 15%        |

---

### 3.6 Dataset Packaging

Final dataset structure:

```
faces/
train.csv
val.csv
test.csv
index.csv
```

---

## 4. Model Architecture

### 4.1 Swin Transformer

Model used:

**swin_tiny_patch4_window7_224**

Key features:

* Uses **shifted window attention**
* Processes images in **local patches**
* Captures both **local and global features**
* Efficient and scalable for vision tasks

The model is initialized with **ImageNet pretrained weights**.

---

### 4.2 Model Modification

Since the original model outputs 1000 classes:

* Final classification head replaced with:

  * Fully connected layer with **2 outputs (Real vs Fake)**

---

## 5. Data Loading and Augmentation

### 5.1 Custom Dataset Class

A custom PyTorch Dataset class was implemented to:

* Load images from file paths
* Apply transformations
* Return tensors

---

### 5.2 Image Transformations

Using **Albumentations**

**Training:**

* Resize (224 × 224)
* Horizontal flip
* Random brightness/contrast
* Normalization
* Tensor conversion

**Validation/Test:**

* Resize
* Normalize
* Tensor conversion

---

### 5.3 DataLoader

* Batch size: 32
* Shuffle enabled (training)
* Optimized for GPU processing

---

## 6. Training Procedure

### 6.1 Loss Function

* CrossEntropyLoss

---

### 6.2 Optimizer

* Adam
* Learning rate: 1e-4

---

### 6.3 Training Strategy

* Initial training: 3 epochs
* Followed by fine-tuning

---

### 6.4 Early Stopping

* Max epochs: 10
* Patience: 2
* Stops when validation accuracy stagnates

---

### 6.5 Output Shape Fix

Original output:

```
[batch, height, width, classes]
```

Converted to:

```
[batch, classes]
```

Using **global average pooling**.

---

## 7. Evaluation Metrics

### 7.1 Accuracy

* Validation Accuracy: **98.22%**
* Test Accuracy: **98.37%**

---

### 7.2 Classification Report

* Precision
* Recall
* F1-score
* Balanced across classes

---

### 7.3 Confusion Matrix

* High True Positives (Fake detected correctly)
* High True Negatives (Real detected correctly)
* Slight bias toward real predictions

---

## 8. Results and Analysis

* High accuracy and strong generalization
* Minimal overfitting
* Transformer architecture highly effective

---

## 9. Conclusion

This project demonstrates a complete deepfake detection pipeline using:

* Efficient preprocessing (BlazeFace)
* Balanced dataset strategy
* Transformer-based learning

The system achieves **high accuracy and reliability** in distinguishing real and fake faces.

---

## 11. Technologies Used

* Python
* PyTorch
* OpenCV
* MediaPipe (BlazeFace)
* Albumentations
* Timm (Swin Transformer)

---

## 12. Summary

This project implements an **end-to-end deepfake detection system**, covering:

* Dataset optimization
* Frame extraction
* Face detection (BlazeFace)
* Model training (Swin Transformer)
* Evaluation

The final system achieves **~98% accuracy**, proving the effectiveness of combining **efficient preprocessing with transformer-based models**. 

