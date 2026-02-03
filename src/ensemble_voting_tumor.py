"""
Ensemble Voting for Tumor Classification
Combines CNN, ResNet50, Random Forest, and Logistic Regression using hard voting
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import joblib
from collections import Counter, defaultdict
import json
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import os


# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Class names
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
num_classes = len(class_names)


# CNN Model Definition (must match training architecture)
class FlexibleCNN(nn.Module):
    def __init__(self, num_classes, num_conv_layers, dropout_rate):
        super(FlexibleCNN, self).__init__()
        layers = []
        in_channels = 3
        
        for i in range(num_conv_layers):
            out_channels = 32 * (2 ** i)
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2, 2))
            in_channels = out_channels
        
        self.conv = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(out_channels, 256)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(256, num_classes)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# Transforms for different models
transform_resnet = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

transform_others = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


def load_models():
    """Load all pre-trained models"""
    print("Loading models...")
    
    # CNN Model
    print("  Loading CNN...")
    cnn_model = FlexibleCNN(4, 4, 0.5).to(device)
    cnn_model = torch.load("models/model_conv4_drop0.5.pt", 
                          map_location=device, weights_only=False)
    cnn_model.eval()
    
    # ResNet50
    print("  Loading ResNet50...")
    resnet_model = torch.load("models/resnet50_best.pt", 
                             map_location=device, weights_only=False)
    resnet_model.eval()
    
    # Random Forest
    print("  Loading Random Forest...")
    rf_model = joblib.load("models/best_tumor_rf.pkl")
    
    # Logistic Regression
    print("  Loading Logistic Regression...")
    logreg_model = joblib.load("models/logreg_tumor.pkl")
    
    print("✅ All models loaded successfully!")
    return cnn_model, resnet_model, rf_model, logreg_model


def prepare_test_data(test_dir):
    """Prepare test data paths and labels"""
    image_paths = []
    labels = []
    class_to_idx = datasets.ImageFolder(test_dir).class_to_idx
    
    for label_name in os.listdir(test_dir):
        class_path = os.path.join(test_dir, label_name)
        if not os.path.isdir(class_path):
            continue
        for fname in os.listdir(class_path):
            image_paths.append(os.path.join(class_path, fname))
            labels.append(class_to_idx[label_name])
    
    return image_paths, labels, class_to_idx


def hard_voting(image_paths, labels, cnn_model, resnet_model, rf_model, logreg_model):
    """Perform hard voting ensemble"""
    print("\n" + "="*70)
    print("Performing Hard Voting Ensemble...")
    print("="*70)
    
    all_preds = []
    all_true = []
    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)
    losses = []
    
    with torch.no_grad():
        for path, label in tqdm(zip(image_paths, labels), 
                               total=len(image_paths), desc="Voting"):
            pil_image = Image.open(path).convert("RGB")
            
            # ResNet prediction
            input_resnet = transform_resnet(pil_image).unsqueeze(0).to(device)
            out_resnet = resnet_model(input_resnet)
            pred_resnet = torch.argmax(out_resnet).item()
            
            # CNN prediction
            input_others = transform_others(pil_image).unsqueeze(0).to(device)
            out_cnn = cnn_model(input_others)
            pred_cnn = torch.argmax(out_cnn).item()
            
            # RF and LogReg predictions (need grayscale 128x128)
            resized = torch.nn.functional.interpolate(input_others, size=(128, 128))
            grayscale = torch.mean(resized, dim=1, keepdim=True)
            features = grayscale.view(grayscale.size(0), -1).cpu().numpy()
            
            pred_rf = rf_model.predict(features)[0]
            pred_logreg = logreg_model.predict(features)[0]
            
            # Hard voting - majority wins
            votes = [pred_cnn, pred_resnet, pred_rf, pred_logreg]
            final_pred = Counter(votes).most_common(1)[0][0]
            
            all_preds.append(final_pred)
            all_true.append(label)
            
            per_class_total[label] += 1
            if final_pred == label:
                per_class_correct[label] += 1
            
            # Calculate loss for tracking
            loss = F.cross_entropy(out_cnn, torch.tensor([label], device=device))
            losses.append(loss.item())
    
    return all_preds, all_true, per_class_correct, per_class_total, losses


def soft_voting(image_paths, labels, cnn_model, resnet_model, rf_model, logreg_model):
    """Perform soft voting ensemble"""
    print("\n" + "="*70)
    print("Performing Soft Voting Ensemble...")
    print("="*70)
    
    all_preds = []
    all_true = []
    losses = []
    
    with torch.no_grad():
        for path, label in tqdm(zip(image_paths, labels), 
                               total=len(image_paths), desc="Voting"):
            pil_image = Image.open(path).convert("RGB")
            
            # Get probability predictions from all models
            input_resnet = transform_resnet(pil_image).unsqueeze(0).to(device)
            out_resnet = resnet_model(input_resnet)
            probs_resnet = F.softmax(out_resnet, dim=1).cpu().numpy()
            
            input_others = transform_others(pil_image).unsqueeze(0).to(device)
            out_cnn = cnn_model(input_others)
            probs_cnn = F.softmax(out_cnn, dim=1).cpu().numpy()
            
            resized = torch.nn.functional.interpolate(input_others, size=(128, 128))
            grayscale = torch.mean(resized, dim=1, keepdim=True)
            features = grayscale.view(grayscale.size(0), -1).cpu().numpy()
            
            probs_rf = rf_model.predict_proba(features)
            probs_logreg = logreg_model.predict_proba(features)
            
            # Average probabilities
            avg_probs = (probs_cnn + probs_resnet + probs_rf + probs_logreg) / 4
            final_pred = np.argmax(avg_probs)
            
            all_preds.append(final_pred)
            all_true.append(label)
            
            loss = F.cross_entropy(out_cnn, torch.tensor([label], device=device))
            losses.append(loss.item())
    
    return all_preds, all_true, losses


def evaluate_and_save_results(all_preds, all_true, per_class_correct, 
                              per_class_total, losses, voting_type, 
                              class_to_idx):
    """Calculate metrics and save results"""
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    
    # Calculate metrics
    results = {
        "voting_type": voting_type,
        "overall_accuracy": accuracy_score(all_true, all_preds),
        "macro_f1": f1_score(all_true, all_preds, average='macro'),
        "macro_precision": precision_score(all_true, all_preds, average='macro'),
        "macro_recall": recall_score(all_true, all_preds, average='macro'),
        "avg_test_loss": np.mean(losses),
        "classification_report": classification_report(all_true, all_preds,
                                                      target_names=class_names,
                                                      output_dict=True)
    }
    
    if per_class_correct:
        results["per_class_accuracy"] = {
            idx_to_class[i]: per_class_correct[i] / per_class_total[i]
            for i in range(num_classes)
        }
    
    # Print results
    print("\n" + "="*70)
    print(f"{voting_type.upper()} RESULTS")
    print("="*70)
    print(f"Overall Accuracy: {results['overall_accuracy']:.4f}")
    print(f"Macro F1 Score: {results['macro_f1']:.4f}")
    print(f"Macro Precision: {results['macro_precision']:.4f}")
    print(f"Macro Recall: {results['macro_recall']:.4f}")
    print(f"Average Test Loss: {results['avg_test_loss']:.4f}")
    
    if per_class_correct:
        print("\nPer-Class Accuracy:")
        for i in range(num_classes):
            print(f"  {idx_to_class[i]:15s}: {per_class_correct[i]/per_class_total[i]:.4f}")
    
    # Save to JSON
    output_file = f"results/tumor_voting_{voting_type}_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\n✅ Results saved to {output_file}")
    
    # Plot confusion matrix
    cm = confusion_matrix(all_true, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Tumor Classification - {voting_type.capitalize()} Voting\nConfusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(f'results/tumor_voting_{voting_type}_cm.png', dpi=300)
    plt.close()
    print(f"✅ Confusion matrix saved to results/tumor_voting_{voting_type}_cm.png")
    
    return results


def main():
    """Main execution"""
    # Setup
    test_dir = "data/tumor/test"
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    # Load models
    cnn_model, resnet_model, rf_model, logreg_model = load_models()
    
    # Prepare test data
    print("\nPreparing test data...")
    image_paths, labels, class_to_idx = prepare_test_data(test_dir)
    print(f"Total test images: {len(image_paths)}")
    
    # HARD VOTING
    all_preds_hard, all_true_hard, per_class_correct, per_class_total, losses_hard = hard_voting(
        image_paths, labels, cnn_model, resnet_model, rf_model, logreg_model)
    
    results_hard = evaluate_and_save_results(
        all_preds_hard, all_true_hard, per_class_correct, 
        per_class_total, losses_hard, "hard", class_to_idx)
    
    # SOFT VOTING (optional)
    print("\n" + "="*70)
    use_soft = input("Do you want to run soft voting as well? (y/n): ").lower() == 'y'
    
    if use_soft:
        all_preds_soft, all_true_soft, losses_soft = soft_voting(
            image_paths, labels, cnn_model, resnet_model, rf_model, logreg_model)
        
        results_soft = evaluate_and_save_results(
            all_preds_soft, all_true_soft, {}, {}, losses_soft, "soft", class_to_idx)
    
    print("\n" + "="*70)
    print("ENSEMBLE VOTING COMPLETE!")
    print("="*70)
    print(f"Hard Voting Accuracy: {results_hard['overall_accuracy']:.4f}")
    if use_soft:
        print(f"Soft Voting Accuracy: {results_soft['overall_accuracy']:.4f}")


if __name__ == "__main__":
    main()
