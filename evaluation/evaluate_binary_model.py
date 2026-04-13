import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import os
import sys

# Add the project root to sys.path to import local modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics_utils import compute_binary_metrics, save_metrics_json
from evaluation.plots import save_confusion_matrix

def evaluate_binary():
    # Configuration
    MODEL_PATH = "models/binary_scam_detector"
    TEST_DATA_PATH = "data/train/test_dataset.csv"
    RESULTS_DIR = "evaluation/results"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 16

    print(f"[INFO] Evaluating Binary Model from: {MODEL_PATH}")
    print(f"[INFO] Using Device: {DEVICE}")

    # 1. Load trained model & tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()

    # 2. Load test dataset
    df = pd.read_csv(TEST_DATA_PATH)
    texts = df["cleaned_sms"].fillna("").tolist()
    y_true = df["binary_label"].tolist()

    # 3. Running inference in batches
    y_pred = []
    print(f"[INFO] Running inference on {len(texts)} samples...")
    
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), BATCH_SIZE)):
            batch_texts = texts[i:i + BATCH_SIZE]
            inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
            outputs = model(**inputs)
            preds = torch.argmax(outputs.logits, dim=-1)
            y_pred.extend(preds.cpu().numpy())

    # 4. Compute metrics
    metrics = compute_binary_metrics(y_true, y_pred)
    print("\n[INFO] Binary Evaluation Metrics:")
    for m, v in metrics.items():
        print(f"  {m}: {v:.4f}")

    # 5. Save results
    save_metrics_json(metrics, os.path.join(RESULTS_DIR, "binary_metrics.json"))
    save_confusion_matrix(
        y_true, y_pred, 
        classes=["Legitimate", "Scam"], 
        filepath=os.path.join(RESULTS_DIR, "binary_confusion_matrix.png"),
        title="Binary Scam Detection Confusion Matrix"
    )

if __name__ == "__main__":
    evaluate_binary()
