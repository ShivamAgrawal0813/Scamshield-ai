import pandas as pd
import torch
import os
import json
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
from metrics_utils import compute_multiclass_metrics, save_metrics
from plots import save_confusion_matrix

# Configuration
MODEL_PATH = "models/scam_type_classifier"
DATA_PATH = "data/train/test_multiclass.csv"
RESULTS_DIR = "evaluation/results"
CLASS_NAMES = [
    "OTP_Banking_Scam", 
    "Financial_Scam", 
    "Job_Work_Scam", 
    "Prize_Reward_Scam", 
    "Phishing_Link_Scam", 
    "Other_Scam"
]

def evaluate():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Load model and tokenizer
    print(f"[INFO] Loading model from {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()

    # Load data
    print(f"[INFO] Loading data from {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    
    # Filter for scams only (Stage-2 evaluation)
    df = df[df['binary_label'] == 1].copy()
    
    # Map CSV labels (1-6) to model labels (0-5)
    # Background: multi_class_label in CSV is 1-6 for scams, 0 for Legitimate.
    # Model was trained with 0-5 for scams.
    df['model_label'] = df['multi_class_label'] - 1
    
    texts = df['sms_text'].tolist()
    labels = df['model_label'].tolist()

    all_preds = []
    
    print(f"[INFO] Evaluating Multi-Class model on {len(texts)} scam messages...")
    batch_size = 16
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i + batch_size]
        
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            all_preds.extend(preds)

    # Compute metrics
    # Note: list(range(len(CLASS_NAMES))) ensures we evaluate all 6 classes even if some are missing in test
    metrics = compute_multiclass_metrics(
        labels, 
        all_preds, 
        labels_list=list(range(len(CLASS_NAMES))), 
        target_names=CLASS_NAMES
    )
    
    # Save metrics
    save_metrics(metrics, os.path.join(RESULTS_DIR, "multiclass_metrics.json"))
    
    # Plot confusion matrix
    save_confusion_matrix(
        labels, 
        all_preds, 
        CLASS_NAMES, 
        os.path.join(RESULTS_DIR, "multiclass_confusion_matrix.png"),
        title="Multi-Class Scam Type Confusion Matrix"
    )

    print("[INFO] Evaluation complete. Results saved in", RESULTS_DIR)
    print("\nClassification Report:")
    print(metrics['classification_report'])

if __name__ == "__main__":
    evaluate()
