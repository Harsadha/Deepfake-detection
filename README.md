# Deepfake Detection using Swin Transformer

This project detects whether a given face image is real or fake. It uses a Swin Transformer architecture for image classification and is deployed using a lightweight Streamlit interface.

---

## Overview

The system takes an input image, applies preprocessing, and feeds it into a trained Swin Transformer model. The model outputs probabilities for two classes: real and fake. The result is displayed along with prediction confidence.

---

## Tech Stack

* Model: Swin Transformer (`swin_tiny_patch4_window7_224`) using timm
* Framework: PyTorch
* Deployment: Streamlit
* Image Processing: OpenCV, Albumentations

---

## Features

* Binary classification of images (Real vs Fake)
* Confidence score for predictions
* Interactive web interface for image upload
* Efficient preprocessing and inference pipeline

---

## Model Details

* Architecture: Swin Transformer (Tiny variant)
* Input size: 224 x 224
* Output classes: 2 (Real, Fake)
* Final layer modified for binary classification

---





