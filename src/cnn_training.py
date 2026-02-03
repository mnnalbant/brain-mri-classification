"""
Convolutional Neural Network Training for Brain MRI Classification
Flexible CNN architecture with configurable layers and dropout
Supports both Tumor and Alzheimer datasets
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt


# Setup
base_path = 'data'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == 'cuda':
    torch.backends.cudnn.benchmark = True

print(f"Using device: {device}")


# Transforms
transform_train = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

transform_test = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


# CNN Model
class FlexibleCNN(nn.Module):
    """
    Flexible CNN with configurable number of convolutional layers and dropout
    
    Args:
        num_classes: Number of output classes
        num_conv_layers: Number of convolutional blocks (1-4)
        dropout_rate: Dropout probability (0.0 for no dropout)
    """
    def __init__(self, num_classes, num_conv_layers, dropout_rate):
        super(FlexibleCNN, self).__init__()
        layers = []
        in_channels = 3
        
        # Build convolutional blocks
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


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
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
    train_report = classification_report(labels_train, preds_train, 
                                        output_dict=True, zero_division=0)
    train_f1 = train_report['macro avg']['f1-score']
    train_recall = train_report['macro avg']['recall']
    
    return train_loss, train_acc, train_f1, train_recall


def validate(model, val_loader, criterion, device):
    """Validate the model"""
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
    val_report = classification_report(labels_val, preds_val, 
                                      output_dict=True, zero_division=0)
    val_f1 = val_report['macro avg']['f1-score']
    val_recall = val_report['macro avg']['recall']
    
    return val_loss, val_acc, val_f1, val_recall


def test_model(model, test_loader, device, class_names):
    """Test the model and return detailed metrics"""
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
    test_report = classification_report(labels_test, preds_test,
                                       target_names=class_names,
                                       output_dict=True, zero_division=0)
    test_f1 = test_report['macro avg']['f1-score']
    test_recall = test_report['macro avg']['recall']
    
    cm = confusion_matrix(labels_test, preds_test)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    
    return test_acc, test_f1, test_recall, per_class_acc, cm


def plot_metric(history, metric, ylabel, test_value, output_path, dataset, num_conv_layers, setting_name):
    """Plot training history for a metric"""
    plt.figure()
    plt.plot(history['epoch'], history[f'train_{metric}'], label=f'Train {metric}')
    plt.plot(history['epoch'], history[f'val_{metric}'], label=f'Val {metric}')
    if test_value is not None:
        plt.scatter([max(history['epoch'])], [test_value], 
                   color='red', label=f'Test {metric}')
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.legend()
    plt.title(f'{ylabel} (Conv {num_conv_layers}, {dataset}, {setting_name})')
    plt.savefig(os.path.join(output_path, 
                f'{metric}_conv{num_conv_layers}_{setting_name}.png'))
    plt.close()


def main():
    """Main training loop for all configurations"""
    # Main hyperparameters
    num_epochs = 30
    learning_rate = 0.001
    early_stop_patience = 5
    
    # Loop settings
    datasets_list = ['tumor', 'alzheimer']
    dropout_settings = [0.0, 0.5]
    summary_table = []
    
    for dataset in datasets_list:
        data_path = os.path.join(base_path, dataset)
        output_path = os.path.join(base_path, f'{dataset}_experiments')
        os.makedirs(output_path, exist_ok=True)
        
        # Load datasets
        train_data = datasets.ImageFolder(os.path.join(data_path, 'train'),
                                         transform=transform_train)
        val_data = datasets.ImageFolder(os.path.join(data_path, 'val'),
                                       transform=transform_test)
        test_data = datasets.ImageFolder(os.path.join(data_path, 'test'),
                                        transform=transform_test)
        
        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_data, batch_size=32, shuffle=False)
        
        for dropout_rate in dropout_settings:
            setting_name = 'drop0.5' if dropout_rate > 0 else 'nodrop'
            
            for num_conv_layers in [1, 2, 3, 4]:
                print(f"\n{'='*70}")
                print(f"Dataset: {dataset} | Conv Layers: {num_conv_layers} | Dropout: {dropout_rate}")
                print('='*70)
                
                model = FlexibleCNN(len(train_data.classes), 
                                   num_conv_layers, dropout_rate).to(device)
                criterion = nn.CrossEntropyLoss()
                optimizer = optim.Adam(model.parameters(), lr=learning_rate, 
                                      weight_decay=1e-5)
                
                best_val_loss = np.inf
                patience = 0
                history = {
                    'epoch': [], 'train_loss': [], 'val_loss': [],
                    'train_acc': [], 'val_acc': [], 'train_f1': [], 'val_f1': [],
                    'train_recall': [], 'val_recall': []
                }
                
                # Training loop
                for epoch in range(num_epochs):
                    train_loss, train_acc, train_f1, train_recall = train_epoch(
                        model, train_loader, criterion, optimizer, device)
                    
                    val_loss, val_acc, val_f1, val_recall = validate(
                        model, val_loader, criterion, device)
                    
                    # Record history
                    history['epoch'].append(epoch + 1)
                    history['train_loss'].append(train_loss)
                    history['val_loss'].append(val_loss)
                    history['train_acc'].append(train_acc)
                    history['val_acc'].append(val_acc)
                    history['train_f1'].append(train_f1)
                    history['val_f1'].append(val_f1)
                    history['train_recall'].append(train_recall)
                    history['val_recall'].append(val_recall)
                    
                    print(f"Epoch {epoch+1}/{num_epochs} - "
                          f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                          f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
                    
                    # Early stopping
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience = 0
                        best_model = model.state_dict()
                    else:
                        patience += 1
                        if patience >= early_stop_patience:
                            print(f"Early stopping at epoch {epoch+1}")
                            break
                
                # Load best model weights
                model.load_state_dict(best_model)
                
                # Test evaluation
                test_acc, test_f1, test_recall, per_class_acc, cm = test_model(
                    model, test_loader, device, train_data.classes)
                
                print(f"\nTest Results:")
                print(f"  Accuracy: {test_acc:.4f}")
                print(f"  F1 Score: {test_f1:.4f}")
                print(f"  Recall: {test_recall:.4f}")
                
                # Save results
                summary_table.append({
                    'dataset': dataset,
                    'conv_layers': num_conv_layers,
                    'dropout': dropout_rate,
                    'test_acc': test_acc,
                    'test_f1': test_f1,
                    'test_recall': test_recall,
                    **{f'class_{i}_acc': acc for i, acc in enumerate(per_class_acc)}
                })
                
                # Save full model
                torch.save(model, os.path.join(output_path,
                          f'model_conv{num_conv_layers}_{setting_name}.pt'))
                
                # Save history + metrics
                result = {
                    'history': history,
                    'test_acc': test_acc,
                    'test_f1': test_f1,
                    'test_recall': test_recall,
                    'per_class_acc': per_class_acc.tolist()
                }
                json.dump(result, open(os.path.join(output_path,
                         f'results_conv{num_conv_layers}_{setting_name}.json'), 'w'))
                
                # Plot metrics
                plot_metric(history, 'loss', 'Loss', None, output_path, 
                           dataset, num_conv_layers, setting_name)
                plot_metric(history, 'acc', 'Accuracy', test_acc, output_path,
                           dataset, num_conv_layers, setting_name)
                plot_metric(history, 'f1', 'F1 Score', test_f1, output_path,
                           dataset, num_conv_layers, setting_name)
                plot_metric(history, 'recall', 'Recall', test_recall, output_path,
                           dataset, num_conv_layers, setting_name)
    
    # Export summary table to CSV
    summary_df = pd.DataFrame(summary_table)
    summary_df.to_csv(os.path.join(base_path, 'cnn_summary_results.csv'), index=False)
    
    print("\n" + "="*70)
    print("✅ All experiments complete! Models saved and summary written to cnn_summary_results.csv")
    print("="*70)


if __name__ == "__main__":
    main()
