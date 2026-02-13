"""
Zenith Farms - Unified Crop Prediction AI
Complete Training Pipeline
- Soil Image Classification (PyTorch CNN)
- Crop Recommendation Model (Random Forest)
"""

import os
import json
import time
import pickle
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd

import config


# ============================================================
# SOIL IMAGE CLASSIFIER
# ============================================================

class SoilDataset(Dataset):
    """Custom Dataset for soil images"""
    
    def __init__(self, root_dir: Path, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        self.class_to_idx = {cls: idx for idx, cls in enumerate(config.SOIL_CLASSES)}
        
        for class_name in config.SOIL_CLASSES:
            class_dir = root_dir / class_name
            if class_dir.exists():
                for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                    for img_path in class_dir.glob(ext):
                        self.images.append(str(img_path))
                        self.labels.append(self.class_to_idx[class_name])
        
        print(f"   Loaded {len(self.images)} images from {root_dir}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            image = Image.new('RGB', (config.IMG_WIDTH, config.IMG_HEIGHT))
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(is_training: bool = True):
    """Get image transforms"""
    if is_training:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop((config.IMG_HEIGHT, config.IMG_WIDTH)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            transforms.RandomRotation(30),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((config.IMG_HEIGHT, config.IMG_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def create_cnn_model(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """Create CNN model for soil classification"""
    print(f"\n   Building {config.MODEL_ARCHITECTURE} model...")
    
    model = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
    
    return model


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})
    
    return running_loss / len(dataloader), 100. * correct / total


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return running_loss / len(dataloader), 100. * correct / total, all_preds, all_labels


def train_soil_classifier():
    """Train the soil image classification model"""
    
    print("\n" + "="*60)
    print("PHASE 1: SOIL IMAGE CLASSIFICATION MODEL")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n   Device: {device}")
    
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    
    # Load dataset
    print("\n   Loading soil image dataset...")
    full_dataset = SoilDataset(config.TRAIN_DIR, transform=get_transforms(is_training=True))
    
    if len(full_dataset) == 0:
        print("   ERROR: No images found in training directory!")
        return None
    
    # Split
    val_size = int(len(full_dataset) * config.VALIDATION_SPLIT)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    
    # Class weights
    class_counts = np.bincount([full_dataset.labels[i] for i in range(len(full_dataset))])
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    class_weights = torch.FloatTensor(class_weights).to(device)
    
    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Model
    model = create_cnn_model(num_classes=config.NUM_SOIL_CLASSES).to(device)
    
    # Training setup
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    patience_counter = 0
    
    print(f"\n   Starting training for {config.EPOCHS} epochs...")
    start_time = time.time()
    
    for epoch in range(config.EPOCHS):
        print(f"\n   Epoch {epoch + 1}/{config.EPOCHS}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)
        
        scheduler.step(val_acc)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'class_names': config.SOIL_CLASSES
            }, config.MODEL_DIR / 'soil_classifier_best.pth')
            print(f"   >> Best model saved! (Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print(f"\n   Early stopping at epoch {epoch + 1}")
                break
    
    training_time = time.time() - start_time
    print(f"\n   Training completed in {training_time/60:.2f} minutes")
    print(f"   Best Validation Accuracy: {best_val_acc:.2f}%")
    
    # Test evaluation
    print("\n   Evaluating on test set...")
    test_dataset = SoilDataset(config.TEST_DIR, transform=get_transforms(is_training=False))
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)
    
    checkpoint = torch.load(config.MODEL_DIR / 'soil_classifier_best.pth', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    _, test_acc, test_preds, test_labels = validate(model, test_loader, criterion, device)
    print(f"   Test Accuracy: {test_acc:.2f}%")
    
    # Save plots
    plot_training_history(history, 'soil_classifier')
    plot_confusion_matrix(test_labels, test_preds, config.SOIL_CLASSES, 'soil_classifier')
    
    return model, history


# ============================================================
# CROP RECOMMENDATION MODEL
# ============================================================

def train_crop_recommendation_model():
    """Train crop recommendation model from CSV data"""
    
    print("\n" + "="*60)
    print("PHASE 2: CROP RECOMMENDATION MODEL")
    print("="*60)
    
    csv_path = config.CSV_FILES['crop_recommendation']
    if not csv_path.exists():
        print(f"   ERROR: CSV file not found: {csv_path}")
        return None
    
    print(f"\n   Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"   Total samples: {len(df)}")
    print(f"   Crops: {df['label'].nunique()}")
    
    # Prepare data
    X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].values
    y = df['label'].values
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=config.RANDOM_SEED, stratify=y_encoded
    )
    
    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")
    
    # Train Random Forest
    print("\n   Training Random Forest classifier...")
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=config.RANDOM_SEED,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    
    rf_train_acc = rf_model.score(X_train, y_train) * 100
    rf_test_acc = rf_model.score(X_test, y_test) * 100
    print(f"   Random Forest - Train: {rf_train_acc:.2f}% | Test: {rf_test_acc:.2f}%")
    
    # Train Gradient Boosting
    print("\n   Training Gradient Boosting classifier...")
    gb_model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=10,
        learning_rate=0.1,
        random_state=config.RANDOM_SEED
    )
    gb_model.fit(X_train, y_train)
    
    gb_train_acc = gb_model.score(X_train, y_train) * 100
    gb_test_acc = gb_model.score(X_test, y_test) * 100
    print(f"   Gradient Boosting - Train: {gb_train_acc:.2f}% | Test: {gb_test_acc:.2f}%")
    
    # Use best model
    best_model = rf_model if rf_test_acc > gb_test_acc else gb_model
    best_name = "Random Forest" if rf_test_acc > gb_test_acc else "Gradient Boosting"
    best_acc = max(rf_test_acc, gb_test_acc)
    
    print(f"\n   Best Model: {best_name} ({best_acc:.2f}%)")
    
    # Save models
    print("\n   Saving models...")
    with open(config.MODEL_DIR / 'crop_recommendation_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    with open(config.MODEL_DIR / 'crop_recommendation_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open(config.MODEL_DIR / 'crop_recommendation_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    
    print("   Models saved!")
    
    # Classification report
    y_pred = best_model.predict(X_test)
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    
    # Confusion matrix
    plot_confusion_matrix(y_test, y_pred, label_encoder.classes_, 'crop_recommendation')
    
    # Feature importance
    if hasattr(best_model, 'feature_importances_'):
        feature_names = ['N', 'P', 'K', 'Temperature', 'Humidity', 'pH', 'Rainfall']
        importance = best_model.feature_importances_
        
        plt.figure(figsize=(10, 6))
        plt.barh(feature_names, importance, color='forestgreen')
        plt.xlabel('Importance')
        plt.title('Feature Importance for Crop Recommendation')
        plt.tight_layout()
        plt.savefig(config.RESULTS_DIR / 'feature_importance.png', dpi=150)
        plt.close()
        print("   Feature importance plot saved!")
    
    return best_model, scaler, label_encoder


# ============================================================
# PLOTTING FUNCTIONS
# ============================================================

def plot_training_history(history: Dict, name: str):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history['train_loss'], label='Train Loss', color='blue')
    axes[0].plot(history['val_loss'], label='Val Loss', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history['train_acc'], label='Train Acc', color='blue')
    axes[1].plot(history['val_acc'], label='Val Acc', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training & Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / f'{name}_history.png', dpi=150)
    plt.close()
    print(f"   Training history saved!")


def plot_confusion_matrix(y_true, y_pred, class_names, name: str):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'{name.replace("_", " ").title()} - Confusion Matrix')
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / f'{name}_confusion_matrix.png', dpi=150)
    plt.close()
    print(f"   Confusion matrix saved!")


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def train_all_models():
    """Train all models"""
    
    print("\n" + "="*60)
    print("ZENITH FARMS - UNIFIED MODEL TRAINING")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    start_time = time.time()
    
    # Phase 1: Soil Classifier
    soil_model, soil_history = train_soil_classifier()
    
    # Phase 2: Crop Recommendation
    crop_model, crop_scaler, crop_encoder = train_crop_recommendation_model()
    
    total_time = time.time() - start_time
    
    # Summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Total Time: {total_time/60:.2f} minutes")
    print(f"\nModels saved to: {config.MODEL_DIR}")
    print(f"Results saved to: {config.RESULTS_DIR}")
    print("\nNext steps:")
    print("  1. Run 'python app.py' to launch the web interface")
    print("  2. Use 'python crop_predictor.py' for command-line predictions")
    print("="*60)


if __name__ == "__main__":
    train_all_models()
