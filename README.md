# Fashion MNIST Ensemble Classification

![Python](https://img.shields.io/badge/python-3.10-blue) ![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.2-orange) ![TensorFlow](https://img.shields.io/badge/tensorflow-2.14-red)

## Overview
This project implements an **end-to-end machine learning pipeline** for classifying images from the Fashion MNIST dataset. It combines **individual classifiers** (Random Forest, Multi-Layer Perceptron, Linear SVM) with **ensemble learning methods** (Voting and Stacking) to achieve higher predictive performance.  

Key goals:
- Preprocess and normalize image data for machine learning models.
- Train and evaluate multiple classifiers using **accuracy, precision, recall, and F1-score**.
- Build **Voting and Stacking ensembles** to improve generalization.
- Visualize comparative metrics and confusion matrices for model interpretability.

---

## Dataset
- **Fashion MNIST**: 70,000 grayscale images (28x28 pixels) of 10 fashion categories:
  `T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`.
- Dataset is split into **70% training** and **30% testing** with stratification to maintain class balance.

---

## Features & Preprocessing
- Pixel values **normalized to [0,1]**.
- Images reshaped into **1D arrays** for scikit-learn models.
- Optional **subset sampling** for faster experimentation.

---

## Models Implemented
### Individual Models
- **Random Forest Classifier** – ensemble of decision trees.
- **Multi-Layer Perceptron (MLP)** – feedforward neural network for nonlinear patterns.
- **Linear SVM** – calibrated for probability estimates and faster computation.

### Ensemble Models
- **Voting Classifier (Soft Voting)** – averages probabilities from all base models.
- **Stacking Classifier** – uses Random Forest as a meta-learner to combine predictions of base models.

---

## Performance Metrics

| Model               | Accuracy | Precision | Recall | F1 Score |
|--------------------|---------|-----------|--------|----------|
| Random Forest       | 0.8692  | 0.8678    | 0.8692 | 0.8676   |
| MLP                 | 0.8759  | 0.8751    | 0.8759 | 0.8746   |
| SVM                 | 0.8193  | 0.8186    | 0.8193 | 0.8184   |
| Voting Ensemble     | 0.8811  | 0.8802    | 0.8811 | 0.8793   |
| **Stacking Ensemble** | **0.8864** | **0.8858** | **0.8864** | **0.8858** |

- **Best Model:** Stacking Ensemble
- Visualizations include **metric comparison plots** and **confusion matrices** to interpret results.

---

## Key Learnings
- Ensembles reduce bias and improve generalization over individual models.
- Neural networks (MLP) capture complex nonlinear relationships effectively.
- Linear SVM, even on a subset, can achieve competitive performance when properly calibrated.
- Stacking ensembles leverage the strengths of multiple base models to achieve the best overall performance.

---
