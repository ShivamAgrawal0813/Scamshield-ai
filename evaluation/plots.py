import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

def plot_confusion_matrix(cm, classes, title='Confusion Matrix', cmap=plt.cm.Blues):
    """
    Plots a confusion matrix using seaborn heatmap.
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

def save_confusion_matrix(y_true, y_pred, classes, filepath, title='Confusion Matrix'):
    """
    Generates, plots, and saves a confusion matrix image.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, classes, title=title)
    plt.savefig(filepath)
    plt.close()
    print(f"[INFO] Confusion matrix saved to {filepath}")
