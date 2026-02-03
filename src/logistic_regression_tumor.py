"""
Logistic Regression for Brain Tumor MRI Classification
Uses newton-cg solver with multinomial classification
"""

import os
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import time
import joblib


# Configuration
BASE_DIR = "data/tumor"
IMG_SIZE = 128
label_map = {
    "glioma": 0,
    "meningioma": 1,
    "notumor": 2,
    "pituitary": 3
}
class_names = list(label_map.keys())


def load_split(split):
    """
    Load a data split (train/val/test) for tumor classification
    
    Args:
        split: Name of the split ('train', 'val', or 'test')
    
    Returns:
        X: Flattened and normalized image features
        y: Corresponding labels
    """
    X, y = [], []
    split_path = os.path.join(BASE_DIR, split)
    
    for folder_name, label in label_map.items():
        folder_path = os.path.join(split_path, folder_name)
        if not os.path.exists(folder_path):
            print(f"Warning: {folder_path} does not exist")
            continue
            
        for filename in os.listdir(folder_path):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                img_path = os.path.join(folder_path, filename)
                try:
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0
                    X.append(img.flatten())
                    y.append(label)
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
    
    return np.array(X), np.array(y)


def main():
    """Main training and evaluation pipeline"""
    print("="*60)
    print("Logistic Regression - Tumor Classification")
    print("="*60)
    
    # Load data
    print("\nLoading training data...")
    X_train, y_train = load_split("train")
    print(f"Training samples: {len(X_train)}")
    print(f"Class distribution: {np.bincount(y_train)}")
    
    print("\nLoading validation data...")
    X_val, y_val = load_split("val")
    print(f"Validation samples: {len(X_val)}")
    
    print("\nLoading test data...")
    X_test, y_test = load_split("test")
    print(f"Test samples: {len(X_test)}")
    
    # Train best model with newton-cg solver
    print("\n" + "="*60)
    print("Training Logistic Regression (newton-cg solver)...")
    print("="*60)
    
    model = LogisticRegression(
        max_iter=3000,
        solver='newton-cg',
        multi_class='multinomial',
        verbose=1
    )
    
    start = time.time()
    model.fit(X_train, y_train)
    duration = time.time() - start
    
    # Evaluate
    print("\n" + "="*60)
    print("Evaluation Results")
    print("="*60)
    
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)
    
    val_acc = accuracy_score(y_val, y_val_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    print(f"\n⏱️  Training completed in {duration:.2f} seconds")
    print(f"✅ Validation Accuracy: {val_acc:.4f}")
    print(f"✅ Test Accuracy: {test_acc:.4f}")
    
    print("\n--- Validation Classification Report ---")
    print(classification_report(y_val, y_val_pred, target_names=class_names))
    
    print("\n--- Test Classification Report ---")
    print(classification_report(y_test, y_test_pred, target_names=class_names))
    
    # Confusion Matrix
    cm_test = confusion_matrix(y_test, y_test_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_test, annot=True, fmt='d',
                xticklabels=class_names, yticklabels=class_names,
                cmap='Blues', cbar_kws={'label': 'Count'})
    plt.title("Logistic Regression - Tumor Classification\nTest Set Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("results/logreg_tumor_confusion_matrix.png", dpi=300)
    plt.show()
    
    # Per-class accuracy
    per_class_acc = cm_test.diagonal() / cm_test.sum(axis=1)
    print("\n--- Per-Class Accuracy ---")
    for class_name, acc in zip(class_names, per_class_acc):
        print(f"{class_name:15s}: {acc:.4f}")
    
    # Save model
    print("\n💾 Saving model...")
    joblib.dump(model, "models/logreg_tumor.pkl")
    print("Model saved to 'models/logreg_tumor.pkl'")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)


if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    main()
