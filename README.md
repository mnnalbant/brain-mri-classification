# Brain MRI Classification: Tumor and Alzheimer's Disease

A comprehensive machine learning and deep learning project for classifying brain MRI images into tumor subtypes and Alzheimer's disease stages.

## Authors
- Burcu Kurnazoğlu
- Meryem Nur Nalbant 
- Alp Küçük 

## Table of Contents
- [Overview](#overview)
- [Datasets](#datasets)
- [Models Implemented](#models-implemented)
- [Key Results](#key-results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Results Summary](#results-summary)
- [References](#references)

## Overview

This project presents a systematic comparison of machine learning and deep learning approaches for multi-class classification of brain MRI images. We address two critical medical imaging tasks:

1. **Brain Tumor Classification**: Classifying MRI scans into four categories (glioma, meningioma, pituitary tumor, no tumor)
2. **Alzheimer's Disease Staging**: Classifying brain scans into four stages (Non-Demented, Very Mild Demented, Mild Demented, Moderate Demented)

### Key Contributions
- Comprehensive comparison of classical ML, deep learning, and transfer learning methods
- Quantitative evaluation of class imbalance handling strategies (SMOTE, class weighting, augmentation)
- Ensemble-based voting framework combining multiple model strengths
- Detailed analysis of model performance across balanced and imbalanced datasets

## Datasets

### Brain Tumor MRI Dataset
- **Source**: [Kaggle](https://www.kaggle.com/dsv/2645886)
- **Resolution**: 512×512 (resized to 128×128 for most experiments)
- **Classes**: 4 (glioma, meningioma, pituitary tumor, no tumor)
- **Split**: 50% train, 25% validation, 25% test
- **Balance**: Relatively balanced across all classes

### Alzheimer MRI Dataset
- **Source**: [HuggingFace](https://huggingface.co/datasets/Falah/Alzheimer_MRI)
- **Resolution**: 128×128
- **Classes**: 4 (Non-Demented, Very Mild Demented, Mild Demented, Moderate Demented)
- **Split**: 50% train, 25% validation, 25% test
- **Balance**: Severely imbalanced, particularly the Moderate Demented class

## Models Implemented

### 1. Logistic Regression
- Multiple solver comparisons (saga, lbfgs, newton-cg)
- PCA dimensionality reduction
- Class weighting and oversampling strategies
- **Best Performance**: 
  - Tumor: 83.9% accuracy
  - Alzheimer: 92.2% accuracy (with oversampling)

### 2. Random Forest Classifier
- Feature extraction using HOG, LBP, and PCA
- SMOTE for handling class imbalance
- Grid search hyperparameter optimization
- Soft voting ensemble of multiple feature sets
- **Best Performance**:
  - Tumor: 92.39% accuracy (soft voting)
  - Alzheimer: 91.0% accuracy (SMOTE + PCA)

### 3. Convolutional Neural Networks (CNN)
- Flexible architecture with 1-4 convolutional layers
- Batch normalization and dropout regularization
- Class weighting for imbalanced data
- Multiple image resolution experiments
- **Best Performance**:
  - Tumor: 85.97% accuracy (4-layer, 0.5 dropout)
  - Alzheimer: 53.2% accuracy (3-layer, 0.5 dropout with class weights)

### 4. Transfer Learning
- **ResNet18**: Residual networks with skip connections
- **ResNet50**: Deeper residual architecture
- **EfficientNet**: Balanced scaling of depth, width, and resolution
- Fine-tuning with class weights
- **Best Performance**:
  - Tumor: 89.2% accuracy (ResNet50)
  - Alzheimer: 52.2% accuracy (ResNet50)

### 5. Ensemble Voting
- Hard voting: Majority vote across models
- Soft voting: Average of predicted probabilities
- Combines CNN, ResNet50, Random Forest, and Logistic Regression
- **Best Performance**:
  - Tumor: 88.5% accuracy (hard voting)
  - Alzheimer: 83.5% accuracy (soft voting)

## Key Results

### Overall Best Models

| Dataset | Model | Accuracy | F1 Score | Key Technique |
|---------|-------|----------|----------|---------------|
| Tumor | Random Forest (Soft Voting) | 92.39% | 0.924 | Multiple feature sets |
| Alzheimer | Logistic Regression | 92.2% | 0.933 | Oversampling |

### Key Findings

1. **Classical models excel with proper preprocessing**: Logistic Regression and Random Forest outperformed deep learning on the imbalanced Alzheimer dataset when combined with SMOTE and feature engineering.

2. **Deep learning requires balanced data**: CNN and transfer learning models struggled with severe class imbalance, achieving only ~52% accuracy on Alzheimer's dataset vs. 85-89% on the balanced tumor dataset.

3. **Ensemble methods improve robustness**: Combining multiple models through voting strategies leveraged complementary strengths and improved overall performance.

4. **Class weighting is crucial**: For deep learning models, class weighting consistently provided the most reliable improvement on imbalanced data.

5. **Feature engineering matters**: HOG features for structural patterns and PCA for dimensionality reduction significantly enhanced Random Forest performance.

## Installation

### Requirements
```bash
Python 3.8+
PyTorch 1.9+
torchvision
scikit-learn
imbalanced-learn
opencv-python
matplotlib
seaborn
pandas
numpy
timm (for EfficientNet)
scikit-image
joblib
```

### Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/brain-mri-classification.git
cd brain-mri-classification

# Install dependencies
pip install -r requirements.txt
```


### Training Models

#### Random Forest
```bash
python src/random_forest_tumor.py
python src/random_forest_alzheimer.py
```

#### Logistic Regression
```bash
python src/logistic_regression_tumor.py
python src/logistic_regression_alzheimer.py
```

#### CNN
```bash
python src/cnn_training.py
```

#### Transfer Learning
```bash
# ResNet18
python src/resnet18_training.py

# ResNet50
python src/resnet50_training.py

# EfficientNet
python src/efficientnet_training.py
```

#### Ensemble Voting
```bash
python src/ensemble_voting_tumor.py
python src/ensemble_voting_alzheimer.py
```

## Project Structure

```
brain-mri-classification/
├── README.md
├── requirements.txt
└──  src/
   ├── random_forest_tumor.py
   ├── random_forest_alzheimer.py
   ├── logistic_regression_tumor.py
   ├── logistic_regression_alzheimer.py
   ├── cnn_training.py
   ├── resnet18_training.py
   ├── resnet50_training.py
   ├── efficientnet_training.py
   ├── ensemble_voting_tumor.py
   └── ensemble_voting_alzheimer.py

```

## Results Summary

### Tumor Dataset Performance

| Model | Accuracy | F1 Score | Notes |
|-------|----------|----------|-------|
| Logistic Regression | 83.9% | 0.84 | newton-cg solver |
| Random Forest | 92.39% | 0.924 | Soft voting with HOG, PCA |
| CNN | 85.97% | 0.863 | 4-layer, 0.5 dropout |
| ResNet50 | 89.2% | 0.891 | With class weights |
| Ensemble Voting | 88.5% | 0.889 | Hard voting |

### Alzheimer Dataset Performance

| Model | Accuracy | F1 Score | Notes |
|-------|----------|----------|-------|
| Logistic Regression | 92.2% | 0.933 | With oversampling |
| Random Forest | 91.0% | 0.89 | SMOTE + 200 PCA |
| CNN | 53.2% | 0.288 | 3-layer, class weights |
| ResNet50 | 52.2% | 0.481 | With class weights |
| Ensemble Voting | 83.5% | 0.855 | Soft voting |

### Class-wise Performance (Best Models)

**Tumor Classification (Random Forest)**
- Glioma: High performance but some confusion with meningioma
- Meningioma: Lower precision due to structural similarity
- No Tumor: 98% recall - excellent detection
- Pituitary: >90% accuracy across all metrics

**Alzheimer Classification (Logistic Regression)**
- Mild Demented: 94.2% accuracy
- Moderate Demented: 88.0% accuracy (improved from <80% with oversampling)
- Non Demented: 94.1% accuracy
- Very Mild Demented: 88.7% accuracy

## Techniques for Handling Class Imbalance

1. **SMOTE (Synthetic Minority Over-sampling Technique)**
   - Generated synthetic samples for minority classes
   - Most effective for Random Forest on Alzheimer dataset

2. **Class Weighting**
   - Adjusted loss function to give more importance to minority classes
   - Critical for deep learning models

3. **Random Oversampling**
   - Duplicated minority class samples
   - Best for Logistic Regression on Alzheimer dataset

4. **Data Augmentation**
   - Rotation, flipping, scaling transformations
   - Tested but often led to overfitting on minority classes

5. **Label Smoothing**
   - Reduced overconfidence in predictions
   - Helped stabilize training but reduced fine-grained distinctions

## References

1. Nickparvar, M. (2021). Brain Tumor MRI Dataset. Kaggle. DOI: 10.34740/KAGGLE/DSV/2645886
2. Salieh, F. G. (2023). Alzheimer MRI Dataset. HuggingFace.
3. Dangeon, T. (2022). Remove Duplicate Images. Kaggle Discussion.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Brain Tumor MRI Dataset provided by Masoud Nickparvar on Kaggle
- Alzheimer MRI Dataset provided by Falah G. Salieh on HuggingFace
- Duplicate image removal code by Dangeon

## Contact

For questions or collaborations, please open an issue in this repository.
