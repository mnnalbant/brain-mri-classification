"""
EfficientNet Transfer Learning for Brain MRI Classification
Uses timm library for EfficientNet-B0
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import timm

base_path = 'data'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
torch.manual_seed(312)

num_epochs = 70
learning_rate = 0.0001
early_stop_patience = 5
datasets_list = ['tumor', 'alzheimer']
summary_table = []


def get_class_weights(train_data, device):
    class_counts = np.bincount([label for _, label in train_data.imgs])
    total = sum(class_counts)
    weights = total / (len(class_counts) * class_counts)
    return torch.tensor(weights, dtype=torch.float).to(device)


def plot_metric(history, metric, ylabel, test_value, output_path, dataset):
    plt.figure()
    plt.plot(history['epoch'], history[f'train_{metric}'], label=f'Train {metric}')
    plt.plot(history['epoch'], history[f'val_{metric}'], label=f'Val {metric}')
    if test_value is not None:
        plt.scatter([max(history['epoch'])], [test_value], color='red', label=f'Test {metric}')
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.legend()
    plt.title(f'{ylabel} ({dataset}, EfficientNet)')
    plt.savefig(os.path.join(output_path, f'{metric}_efficientnet.png'))
    plt.close()


for dataset in datasets_list:
    data_path = os.path.join(base_path, dataset)
    output_path = os.path.join(base_path, f'{dataset}_efficientnet_experiments')
    os.makedirs(output_path, exist_ok=True)
    
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_data = datasets.ImageFolder(os.path.join(data_path, 'train'), transform=transform_train)
    val_data = datasets.ImageFolder(os.path.join(data_path, 'val'), transform=transform_test)
    test_data = datasets.ImageFolder(os.path.join(data_path, 'test'), transform=transform_test)
    
    weights = get_class_weights(train_data, device)
    
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)
    
    print(f"\n{'='*70}\nDataset: {dataset} | Model: EfficientNet\n{'='*70}")
    
    model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=len(train_data.classes))
    model = model.to(device)
    
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True
    
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    
    best_val_loss = np.inf
    patience = 0
    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'train_acc': [], 
               'val_acc': [], 'train_f1': [], 'val_f1': [], 'train_recall': [], 'val_recall': []}
    
    for epoch in range(num_epochs):
        model.train()
        train_loss, correct_train, total_train = 0, 0, 0
        preds_train, labels_train = [], []
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            preds_train.extend(predicted.cpu().numpy())
            labels_train.extend(labels.cpu().numpy())
        
        train_loss /= len(train_loader.dataset)
        train_acc = correct_train / total_train
        train_report = classification_report(labels_train, preds_train, output_dict=True, zero_division=0)
        train_f1 = train_report['macro avg']['f1-score']
        train_recall = train_report['macro avg']['recall']
        
        model.eval()
        val_loss, correct_val, total_val = 0, 0, 0
        preds_val, labels_val = [], []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                preds_val.extend(predicted.cpu().numpy())
                labels_val.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader.dataset)
        val_acc = correct_val / total_val
        val_report = classification_report(labels_val, preds_val, output_dict=True, zero_division=0)
        val_f1 = val_report['macro avg']['f1-score']
        val_recall = val_report['macro avg']['recall']
        
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)
        history['train_recall'].append(train_recall)
        history['val_recall'].append(val_recall)
        
        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience = 0
            best_model = model.state_dict()
        else:
            patience += 1
            if patience >= early_stop_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    model.load_state_dict(best_model)
    
    model.eval()
    correct_test, total_test = 0, 0
    preds_test, labels_test = [], []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total_test += labels.size(0)
            correct_test += (predicted == labels).sum().item()
            preds_test.extend(predicted.cpu().numpy())
            labels_test.extend(labels.cpu().numpy())
    
    test_acc = correct_test / total_test
    test_report = classification_report(labels_test, preds_test, target_names=train_data.classes,
                                       output_dict=True, zero_division=0)
    test_f1 = test_report['macro avg']['f1-score']
    test_recall = test_report['macro avg']['recall']
    cm = confusion_matrix(labels_test, preds_test)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    
    print(f"\nTest Results: Accuracy: {test_acc:.4f}, F1: {test_f1:.4f}")
    
    summary_table.append({
        'dataset': dataset, 'model': 'efficientnet', 'test_acc': test_acc,
        'test_f1': test_f1, 'test_recall': test_recall,
        **{f'class_{i}_acc': acc for i, acc in enumerate(per_class_acc)}
    })
    
    torch.save(model, os.path.join(output_path, 'efficientnet_best.pt'))
    result = {'history': history, 'test_acc': test_acc, 'test_f1': test_f1,
              'test_recall': test_recall, 'per_class_acc': per_class_acc.tolist()}
    json.dump(result, open(os.path.join(output_path, 'results_efficientnet.json'), 'w'))
    
    plot_metric(history, 'loss', 'Loss', None, output_path, dataset)
    plot_metric(history, 'acc', 'Accuracy', test_acc, output_path, dataset)
    plot_metric(history, 'f1', 'F1 Score', test_f1, output_path, dataset)
    plot_metric(history, 'recall', 'Recall', test_recall, output_path, dataset)

summary_df = pd.DataFrame(summary_table)
summary_df.to_csv(os.path.join(base_path, 'efficientnet_summary_results.csv'), index=False)
print("\n" + "="*70 + "\n✅ EfficientNet transfer learning complete!\n" + "="*70)
