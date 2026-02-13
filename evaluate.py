"""
Zenith Farms - Soil Classification AI
Model Evaluation and Visualization Module
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json

import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
    auc,
    precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import config
from data_loader import get_test_generator
from predict import SoilClassifier


def comprehensive_evaluation(model_path: str = None) -> Dict:
    """
    Perform comprehensive model evaluation on test set
    
    Args:
        model_path: Path to trained model. If None, uses default.
    
    Returns:
        Dictionary containing all evaluation metrics
    """
    
    print("\n" + "=" * 60)
    print("🧪 ZENITH FARMS - COMPREHENSIVE MODEL EVALUATION")
    print("=" * 60)
    
    # Load model
    classifier = SoilClassifier(model_path)
    model = classifier.model
    
    # Load test data
    test_generator = get_test_generator(config.TEST_DIR, batch_size=1)
    
    # Get predictions
    print("\n📊 Generating predictions on test set...")
    
    all_predictions = []
    all_probabilities = []
    all_labels = []
    all_filenames = []
    
    for i in tqdm(range(len(test_generator)), desc="Evaluating"):
        x, y = test_generator[i]
        probs = model.predict(x, verbose=0)[0]
        pred = np.argmax(probs)
        true_label = np.argmax(y[0])
        
        all_probabilities.append(probs)
        all_predictions.append(pred)
        all_labels.append(true_label)
        all_filenames.append(test_generator.filenames[i])
    
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    all_labels = np.array(all_labels)
    
    # Calculate metrics
    print("\n📈 Calculating metrics...")
    
    metrics = {}
    
    # Overall accuracy
    accuracy = np.mean(all_predictions == all_labels)
    metrics['accuracy'] = accuracy
    print(f"\n   Overall Accuracy: {accuracy:.4f}")
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_predictions, average=None
    )
    
    metrics['per_class'] = {}
    for i, class_name in enumerate(config.SOIL_CLASSES):
        metrics['per_class'][class_name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1_score': float(f1[i]),
            'support': int(support[i])
        }
    
    # Macro and weighted averages
    metrics['macro_precision'] = float(np.mean(precision))
    metrics['macro_recall'] = float(np.mean(recall))
    metrics['macro_f1'] = float(np.mean(f1))
    
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average='weighted'
    )
    metrics['weighted_precision'] = float(precision_w)
    metrics['weighted_recall'] = float(recall_w)
    metrics['weighted_f1'] = float(f1_w)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    metrics['confusion_matrix'] = cm.tolist()
    
    # Classification report
    report = classification_report(
        all_labels, 
        all_predictions, 
        target_names=config.SOIL_CLASSES,
        output_dict=True
    )
    metrics['classification_report'] = report
    
    # Print detailed results
    print("\n" + "-" * 60)
    print("📋 Classification Report:")
    print("-" * 60)
    print(classification_report(all_labels, all_predictions, target_names=config.SOIL_CLASSES))
    
    # Generate visualizations
    print("\n🎨 Generating visualizations...")
    
    # 1. Confusion Matrix
    plot_confusion_matrix(cm, config.SOIL_CLASSES)
    
    # 2. Per-class metrics bar chart
    plot_per_class_metrics(metrics['per_class'])
    
    # 3. ROC curves
    plot_roc_curves(all_labels, all_probabilities)
    
    # 4. Precision-Recall curves
    plot_precision_recall_curves(all_labels, all_probabilities)
    
    # 5. Prediction confidence distribution
    plot_confidence_distribution(all_predictions, all_labels, all_probabilities)
    
    # 6. Sample predictions grid
    plot_sample_predictions(test_generator, model)
    
    # 7. Misclassified samples analysis
    misclassified_analysis(all_predictions, all_labels, all_probabilities, all_filenames)
    
    # Save metrics
    metrics_path = config.RESULTS_DIR / 'evaluation_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\n✅ Metrics saved: {metrics_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 EVALUATION SUMMARY")
    print("=" * 60)
    print(f"   Accuracy:           {metrics['accuracy']:.4f}")
    print(f"   Macro Precision:    {metrics['macro_precision']:.4f}")
    print(f"   Macro Recall:       {metrics['macro_recall']:.4f}")
    print(f"   Macro F1-Score:     {metrics['macro_f1']:.4f}")
    print(f"   Weighted F1-Score:  {metrics['weighted_f1']:.4f}")
    print("=" * 60)
    
    return metrics


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str]):
    """Plot and save confusion matrix"""
    
    plt.figure(figsize=(10, 8))
    
    # Normalized confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create heatmap
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2%',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        cbar_kws={'label': 'Percentage'}
    )
    
    # Add raw counts as text
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(
                j + 0.5, i + 0.7, f'({cm[i, j]})',
                ha='center', va='center', fontsize=8, color='gray'
            )
    
    plt.title('🌾 Soil Classification - Confusion Matrix\n(Percentage with raw counts)', 
              fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=11)
    plt.ylabel('True Label', fontsize=11)
    plt.tight_layout()
    
    save_path = config.RESULTS_DIR / 'confusion_matrix_detailed.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Confusion matrix: {save_path}")


def plot_per_class_metrics(per_class_metrics: Dict):
    """Plot per-class precision, recall, and F1 scores"""
    
    classes = list(per_class_metrics.keys())
    precision = [per_class_metrics[c]['precision'] for c in classes]
    recall = [per_class_metrics[c]['recall'] for c in classes]
    f1 = [per_class_metrics[c]['f1_score'] for c in classes]
    
    x = np.arange(len(classes))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars1 = ax.bar(x - width, precision, width, label='Precision', color='#3498db')
    bars2 = ax.bar(x, recall, width, label='Recall', color='#2ecc71')
    bars3 = ax.bar(x + width, f1, width, label='F1-Score', color='#e74c3c')
    
    ax.set_xlabel('Soil Type', fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('🌾 Per-Class Performance Metrics', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=15, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    save_path = config.RESULTS_DIR / 'per_class_metrics.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Per-class metrics: {save_path}")


def plot_roc_curves(y_true: np.ndarray, y_probs: np.ndarray):
    """Plot ROC curves for each class"""
    
    plt.figure(figsize=(10, 8))
    
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
    
    for i, (class_name, color) in enumerate(zip(config.SOIL_CLASSES, colors)):
        # Binary labels for this class
        y_binary = (y_true == i).astype(int)
        
        fpr, tpr, _ = roc_curve(y_binary, y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color=color, lw=2, 
                label=f'{class_name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=11)
    plt.ylabel('True Positive Rate', fontsize=11)
    plt.title('🌾 ROC Curves - Soil Classification', fontsize=12, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    save_path = config.RESULTS_DIR / 'roc_curves.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ ROC curves: {save_path}")


def plot_precision_recall_curves(y_true: np.ndarray, y_probs: np.ndarray):
    """Plot precision-recall curves for each class"""
    
    plt.figure(figsize=(10, 8))
    
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
    
    for i, (class_name, color) in enumerate(zip(config.SOIL_CLASSES, colors)):
        # Binary labels for this class
        y_binary = (y_true == i).astype(int)
        
        precision, recall, _ = precision_recall_curve(y_binary, y_probs[:, i])
        pr_auc = auc(recall, precision)
        
        plt.plot(recall, precision, color=color, lw=2,
                label=f'{class_name} (AP = {pr_auc:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=11)
    plt.ylabel('Precision', fontsize=11)
    plt.title('🌾 Precision-Recall Curves - Soil Classification', fontsize=12, fontweight='bold')
    plt.legend(loc='lower left')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    save_path = config.RESULTS_DIR / 'precision_recall_curves.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Precision-Recall curves: {save_path}")


def plot_confidence_distribution(
    predictions: np.ndarray, 
    labels: np.ndarray, 
    probabilities: np.ndarray
):
    """Plot confidence distribution for correct and incorrect predictions"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Get max confidence for each prediction
    max_confidences = np.max(probabilities, axis=1)
    
    correct_mask = predictions == labels
    correct_confidences = max_confidences[correct_mask]
    incorrect_confidences = max_confidences[~correct_mask]
    
    # Plot 1: Histogram of confidences
    ax1 = axes[0]
    ax1.hist(correct_confidences, bins=20, alpha=0.7, label='Correct', color='#2ecc71', edgecolor='white')
    ax1.hist(incorrect_confidences, bins=20, alpha=0.7, label='Incorrect', color='#e74c3c', edgecolor='white')
    ax1.set_xlabel('Confidence', fontsize=11)
    ax1.set_ylabel('Count', fontsize=11)
    ax1.set_title('Confidence Distribution', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Plot 2: Box plot by class
    ax2 = axes[1]
    
    class_confidences = []
    class_labels_list = []
    for i, class_name in enumerate(config.SOIL_CLASSES):
        mask = labels == i
        class_confidences.extend(max_confidences[mask])
        class_labels_list.extend([class_name] * np.sum(mask))
    
    import pandas as pd
    df = pd.DataFrame({'Soil Type': class_labels_list, 'Confidence': class_confidences})
    
    colors = ['#8B7355', '#2C2C2C', '#CD853F', '#8B4513']
    boxprops = dict(linewidth=2)
    
    bp = ax2.boxplot(
        [df[df['Soil Type'] == c]['Confidence'] for c in config.SOIL_CLASSES],
        labels=config.SOIL_CLASSES,
        patch_artist=True
    )
    
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_xlabel('Soil Type', fontsize=11)
    ax2.set_ylabel('Confidence', fontsize=11)
    ax2.set_title('Confidence by Soil Type', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='x', rotation=15)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.suptitle('🌾 Prediction Confidence Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = config.RESULTS_DIR / 'confidence_distribution.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Confidence distribution: {save_path}")


def plot_sample_predictions(test_generator, model, num_samples: int = 12):
    """Plot grid of sample predictions"""
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    # Randomly select samples
    indices = np.random.choice(len(test_generator), min(num_samples, len(test_generator)), replace=False)
    
    for idx, ax in enumerate(axes):
        if idx >= len(indices):
            ax.axis('off')
            continue
        
        i = indices[idx]
        x, y = test_generator[i]
        
        # Predict
        probs = model.predict(x, verbose=0)[0]
        pred_class = np.argmax(probs)
        true_class = np.argmax(y[0])
        confidence = probs[pred_class] * 100
        
        # Display image
        img = x[0]
        if img.max() <= 1:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
        
        ax.imshow(img)
        
        # Set title with color based on correct/incorrect
        pred_name = config.SOIL_CLASSES[pred_class]
        true_name = config.SOIL_CLASSES[true_class]
        
        if pred_class == true_class:
            title_color = 'green'
            title = f"✓ {pred_name}\n({confidence:.1f}%)"
        else:
            title_color = 'red'
            title = f"✗ {pred_name}\n(True: {true_name})"
        
        ax.set_title(title, fontsize=10, color=title_color, fontweight='bold')
        ax.axis('off')
    
    plt.suptitle('🌾 Sample Predictions from Test Set', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = config.RESULTS_DIR / 'sample_predictions.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Sample predictions: {save_path}")


def misclassified_analysis(
    predictions: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    filenames: List[str]
):
    """Analyze misclassified samples"""
    
    incorrect_mask = predictions != labels
    incorrect_indices = np.where(incorrect_mask)[0]
    
    if len(incorrect_indices) == 0:
        print("   ✅ No misclassified samples!")
        return
    
    print(f"\n📊 Misclassification Analysis ({len(incorrect_indices)} errors)")
    
    # Create confusion pairs
    confusion_pairs = {}
    for idx in incorrect_indices:
        true_class = config.SOIL_CLASSES[labels[idx]]
        pred_class = config.SOIL_CLASSES[predictions[idx]]
        pair = (true_class, pred_class)
        
        if pair not in confusion_pairs:
            confusion_pairs[pair] = []
        
        confusion_pairs[pair].append({
            'filename': filenames[idx],
            'confidence': float(probabilities[idx][predictions[idx]]),
            'true_confidence': float(probabilities[idx][labels[idx]])
        })
    
    # Report most common confusions
    print("\n   Most Common Confusions:")
    sorted_pairs = sorted(confusion_pairs.items(), key=lambda x: len(x[1]), reverse=True)
    
    for (true_class, pred_class), samples in sorted_pairs[:5]:
        avg_conf = np.mean([s['confidence'] for s in samples])
        print(f"   • {true_class} → {pred_class}: {len(samples)} samples (avg conf: {avg_conf:.1f}%)")
    
    # Save detailed analysis
    analysis = {
        'total_errors': len(incorrect_indices),
        'error_rate': float(len(incorrect_indices) / len(predictions)),
        'confusion_pairs': {
            f"{k[0]} -> {k[1]}": {
                'count': len(v),
                'samples': v[:5]  # Top 5 examples
            }
            for k, v in confusion_pairs.items()
        }
    }
    
    analysis_path = config.RESULTS_DIR / 'misclassification_analysis.json'
    with open(analysis_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"   ✅ Analysis saved: {analysis_path}")


def main():
    """Main entry point for evaluation"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Soil Classification Model')
    parser.add_argument('--model', '-m', help='Path to model file')
    args = parser.parse_args()
    
    metrics = comprehensive_evaluation(args.model)
    
    print("\n✅ Evaluation complete! Check the results folder for visualizations.")


if __name__ == "__main__":
    main()





