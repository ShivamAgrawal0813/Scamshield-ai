import json
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, precision_recall_fscore_support, classification_report

def compute_binary_metrics(y_true, y_pred):
    """
    Computes standard binary classification metrics.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="binary")),
        "recall": float(recall_score(y_true, y_pred, average="binary")),
        "f1": float(f1_score(y_true, y_pred, average="binary"))
    }

def compute_multiclass_metrics(y_true, y_pred, labels_list=None, target_names=None):
    """
    Computes metrics for multi-class classification, including macro and weighted averages.
    """
    # Summary metrics
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    
    # Detailed report
    report = classification_report(y_true, y_pred, labels=labels_list, target_names=target_names, zero_division=0)
    
    return {
        "accuracy": float(acc),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "classification_report": report
    }

def save_metrics(metrics, filepath):
    """
    Saves metrics dictionary to a JSON file.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"[INFO] Metrics saved to {filepath}")
