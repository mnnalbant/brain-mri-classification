"""
Random Forest Classifier for Brain Tumor MRI Classification
Features: HOG, LBP, PCA, and Raw pixel features with soft voting ensemble
"""

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from skimage.feature import hog, local_binary_pattern


# Feature extraction functions
def extract_hog_features(img):
    """Extract Histogram of Oriented Gradients features"""
    features, _ = hog(img, orientations=9, pixels_per_cell=(8, 8),
                     cells_per_block=(2, 2), block_norm='L2-Hys',
                     visualize=True)
    return features


def extract_lbp_features(img):
    """Extract Local Binary Pattern features"""
    lbp = local_binary_pattern(img, P=8, R=1, method='uniform')
    (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    return hist


def load_dataset(base_path, img_size=128, feature_type='raw', pca_model=None):
    """
    Load and preprocess dataset with specified feature extraction
    
    Args:
        base_path: Root directory containing class folders
        img_size: Target image size for resizing
        feature_type: Type of features to extract ('raw', 'hog', 'lbp', 'pca')
        pca_model: Pre-fitted PCA model for dimensionality reduction
    
    Returns:
        features: Extracted features array
        labels: Corresponding labels array
    """
    features = []
    labels = []
    class_map = {'glioma': 0, 'meningioma': 1, 'pituitary': 2, 'notumor': 3}
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    
    for label_name in os.listdir(base_path):
        class_folder = os.path.join(base_path, label_name)
        if not os.path.isdir(class_folder):
            continue
            
        for image_name in os.listdir(class_folder):
            if not any(image_name.lower().endswith(ext) for ext in valid_extensions):
                continue
                
            img_path = os.path.join(class_folder, image_name)
            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.resize(img, (img_size, img_size))
                
                if feature_type == 'hog':
                    feat = extract_hog_features(img)
                elif feature_type == 'lbp':
                    feat = extract_lbp_features(img)
                else:  # 'raw' or 'pca'
                    feat = img.flatten() / 255.0
                
                features.append(feat)
                labels.append(class_map[label_name.lower()])
            except:
                continue
    
    features = np.array(features)
    if feature_type == 'pca' and pca_model:
        features = pca_model.transform(features)
    
    return features, np.array(labels)


def main():
    """Main training and evaluation pipeline"""
    # Paths - UPDATE THESE TO YOUR DATA DIRECTORIES
    train_dir = "data/tumor/train"
    val_dir = "data/tumor/val"
    test_dir = "data/tumor/test"
    
    # Configuration
    methods = ['raw', 'pca', 'hog', 'lbp']
    results = {}
    
    print("Loading raw pixel features...")
    # Load raw pixel features first (used for PCA too)
    X_train_raw, y_train = load_dataset(train_dir, feature_type='raw')
    X_test_raw, y_test = load_dataset(test_dir, feature_type='raw')
    
    print("Fitting PCA...")
    # Fit PCA with 100 components
    pca = PCA(n_components=100)
    X_train_pca = pca.fit_transform(X_train_raw)
    X_test_pca = pca.transform(X_test_raw)
    
    # Loop through all methods
    for method in methods:
        print(f"\nTraining Random Forest with {method.upper()} features...")
        
        if method == 'raw':
            X_train, X_test = X_train_raw, X_test_raw
        elif method == 'pca':
            X_train, X_test = X_train_pca, X_test_pca
        else:
            X_train, y_train = load_dataset(train_dir, feature_type=method)
            X_test, y_test = load_dataset(test_dir, feature_type=method)
        
        # Train Random Forest
        clf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42)
        clf.fit(X_train, y_train)
        
        # Evaluate
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        results[method] = {'accuracy': acc, 'confusion_matrix': cm, 'f1': f1}
        print(f"  Accuracy: {acc:.4f}, F1: {f1:.4f}")
    
    # Visualization - Accuracy and F1 comparison
    accs = [results[m]['accuracy'] for m in methods]
    f1s = [results[m]['f1'] for m in methods]
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.barplot(x=methods, y=accs)
    plt.title("Accuracy Comparison")
    plt.ylabel("Accuracy")
    
    plt.subplot(1, 2, 2)
    sns.barplot(x=methods, y=f1s)
    plt.title("F1-score Comparison")
    plt.ylabel("F1 Score")
    plt.tight_layout()
    plt.savefig("results/rf_tumor_comparison.png")
    plt.show()
    
    # Plot confusion matrices
    for method in methods:
        plt.figure(figsize=(5, 4))
        sns.heatmap(results[method]['confusion_matrix'], annot=True, fmt="d",
                   cmap="Blues")
        plt.title(f"Confusion Matrix - {method.upper()}")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(f"results/rf_tumor_cm_{method}.png")
        plt.close()
    
    # ENSEMBLE: Soft Voting
    print("\n" + "="*50)
    print("Training Ensemble with Soft Voting...")
    print("="*50)
    
    # Load all required training sets for ensemble
    X_train_hog, y_train_hog = load_dataset(train_dir, feature_type='hog')
    X_test_hog, y_test_hog = load_dataset(test_dir, feature_type='hog')
    
    X_train_lbp, y_train_lbp = load_dataset(train_dir, feature_type='lbp')
    X_test_lbp, y_test_lbp = load_dataset(test_dir, feature_type='lbp')
    
    # Train individual classifiers
    clf_pca = RandomForestClassifier(n_estimators=150, max_depth=30, random_state=42)
    clf_hog = RandomForestClassifier(n_estimators=150, max_depth=30, random_state=42)
    clf_lbp = RandomForestClassifier(n_estimators=150, max_depth=30, random_state=42)
    
    print("Training PCA model...")
    clf_pca.fit(X_train_pca, y_train)
    print("Training HOG model...")
    clf_hog.fit(X_train_hog, y_train)
    print("Training LBP model...")
    clf_lbp.fit(X_train_lbp, y_train)
    
    # Get probability predictions
    proba_pca = clf_pca.predict_proba(X_test_pca)
    proba_hog = clf_hog.predict_proba(X_test_hog)
    proba_lbp = clf_lbp.predict_proba(X_test_lbp)
    
    # Average the probabilities (soft voting)
    avg_proba = (proba_pca + proba_hog + proba_lbp) / 3.0
    
    # Final predicted class = argmax of average probability
    y_pred_vote = np.argmax(avg_proba, axis=1)
    
    # Evaluate voting results
    acc_vote = accuracy_score(y_test, y_pred_vote)
    cm_vote = confusion_matrix(y_test, y_pred_vote)
    f1_vote = f1_score(y_test, y_pred_vote, average='weighted')
    
    results['voting'] = {'accuracy': acc_vote, 'confusion_matrix': cm_vote, 'f1': f1_vote}
    
    print(f"\nEnsemble Voting Results:")
    print(f"  Accuracy: {acc_vote:.4f}")
    print(f"  F1 Score: {f1_vote:.4f}")
    
    # Plot Voting Classifier Results
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm_vote, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix - VOTING")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig("results/rf_tumor_cm_voting.png")
    plt.show()
    
    # Update comparison plots with voting
    methods.append('voting')
    accs.append(acc_vote)
    f1s.append(f1_vote)
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.barplot(x=methods, y=accs)
    plt.title("Accuracy Comparison (with Voting)")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=45)
    
    plt.subplot(1, 2, 2)
    sns.barplot(x=methods, y=f1s)
    plt.title("F1-score Comparison (with Voting)")
    plt.ylabel("F1 Score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("results/rf_tumor_final_comparison.png")
    plt.show()
    
    print("\n" + "="*50)
    print("Training complete! Results saved to 'results/' directory")
    print("="*50)


if __name__ == "__main__":
    # Create results directory if it doesn't exist
    os.makedirs("results", exist_ok=True)
    main()
