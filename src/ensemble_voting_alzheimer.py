"""
Ensemble Voting for Alzheimer Classification
Uses soft voting as it performs better on imbalanced data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import joblib
import json
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ['Mild_Demented', 'Moderate_Demented', 'Non_Demented', 'Very_Mild_Demented']
num_classes = len(class_names)

# CNN Model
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
    print("Loading models...")
    cnn_model = FlexibleCNN(4, 3, 0.5).to(device)
    cnn_model = torch.load("models/model_conv3_drop0.5_alzheimer.pt", map_location=device, weights_only=False)
    cnn_model.eval()
    resnet_model = torch.load("models/resnet50_alzheimer_best.pt", map_location=device, weights_only=False)
    resnet_model.eval()
    rf_model = joblib.load("models/best_alzheimer_rf.pkl")
    logreg_model = joblib.load("models/logreg_alzheimer.pkl")
    print("✅ All models loaded!")
    return cnn_model, resnet_model, rf_model, logreg_model

def prepare_test_data(test_dir):
    image_paths, labels = [], []
    class_to_idx = datasets.ImageFolder(test_dir).class_to_idx
    for label_name in os.listdir(test_dir):
        class_path = os.path.join(test_dir, label_name)
        if not os.path.isdir(class_path):
            continue
        for fname in os.listdir(class_path):
            image_paths.append(os.path.join(class_path, fname))
            labels.append(class_to_idx[label_name])
    return image_paths, labels, class_to_idx

def soft_voting(image_paths, labels, cnn_model, resnet_model, rf_model, logreg_model):
    print("\n" + "="*70)
    print("Performing Soft Voting Ensemble...")
    print("="*70)
    all_preds, all_true, losses = [], [], []
    with torch.no_grad():
        for path, label in tqdm(zip(image_paths, labels), total=len(image_paths)):
            pil_image = Image.open(path).convert("RGB")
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
            avg_probs = (probs_cnn + probs_resnet + probs_rf + probs_logreg) / 4
            final_pred = np.argmax(avg_probs)
            all_preds.append(final_pred)
            all_true.append(label)
            loss = F.cross_entropy(out_cnn, torch.tensor([label], device=device))
            losses.append(loss.item())
    return all_preds, all_true, losses

def evaluate_and_save_results(all_preds, all_true, losses, class_to_idx):
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    results = {
        "overall_accuracy": accuracy_score(all_true, all_preds),
        "macro_f1": f1_score(all_true, all_preds, average='macro'),
        "macro_precision": precision_score(all_true, all_preds, average='macro'),
        "macro_recall": recall_score(all_true, all_preds, average='macro'),
        "avg_test_loss": np.mean(losses),
        "classification_report": classification_report(all_true, all_preds, target_names=class_names, output_dict=True)
    }
    cm = confusion_matrix(all_true, all_preds)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    results["per_class_accuracy"] = {idx_to_class[i]: acc for i, acc in enumerate(per_class_acc)}
    
    print("\n" + "="*70)
    print("SOFT VOTING RESULTS")
    print("="*70)
    print(f"Overall Accuracy: {results['overall_accuracy']:.4f}")
    print(f"Macro F1: {results['macro_f1']:.4f}")
    print("\nPer-Class Accuracy:")
    for i in range(num_classes):
        print(f"  {idx_to_class[i]:25s}: {per_class_acc[i]:.4f}")
    
    with open("results/alzheimer_voting_soft_results.json", "w") as f:
        json.dump(results, f, indent=4)
    print("\n✅ Results saved!")
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Alzheimer Classification - Soft Voting\nConfusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('results/alzheimer_voting_soft_cm.png', dpi=300)
    plt.close()
    return results

def main():
    test_dir = "data/alzheimer/test"
    os.makedirs("results", exist_ok=True)
    cnn_model, resnet_model, rf_model, logreg_model = load_models()
    image_paths, labels, class_to_idx = prepare_test_data(test_dir)
    print(f"Total test images: {len(image_paths)}")
    all_preds, all_true, losses = soft_voting(image_paths, labels, cnn_model, resnet_model, rf_model, logreg_model)
    results = evaluate_and_save_results(all_preds, all_true, losses, class_to_idx)
    print("\n" + "="*70)
    print("ENSEMBLE VOTING COMPLETE!")
    print("="*70)
    print(f"Soft Voting Accuracy: {results['overall_accuracy']:.4f}")

if __name__ == "__main__":
    main()
