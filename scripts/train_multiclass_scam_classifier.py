import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import logging
import os
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed
)

# Setup logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

# Mapping scam categories to IDs (Stage-2 only handles Scam categories)
SCAM_LABEL_MAP = {
    "OTP_Banking_Scam": 0,
    "Financial_Scam": 1,
    "Job_Work_Scam": 2,
    "Prize_Reward_Scam": 3,
    "Phishing_Link_Scam": 4,
    "Other_Scam": 5
}
ID_TO_LABEL = {v: k for k, v in SCAM_LABEL_MAP.items()}

def load_and_filter_data(file_path):
    """Loads CSV and filters for scam messages only."""
    df = pd.read_csv(file_path)
    # Stage-2 rule: Only train on scam messages
    df = df[df['binary_label'] == 1].dropna(subset=['cleaned_sms'])
    
    # Map text to IDs
    df['label'] = df['scam_label'].map(SCAM_LABEL_MAP)
    df = df.rename(columns={'cleaned_sms': 'text'})
    
    # Select only necessary columns
    return df[['text', 'label', 'sms_text']]

def compute_metrics(pred):
    """Computes macro metrics for multi-class classification."""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    
    # Use macro-average for imbalanced classes
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='macro', zero_division=0)
    acc = accuracy_score(labels, preds)
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    # 1. Load Datasets
    logging.info("Loading and filtering scam datasets")
    train_df = load_and_filter_data("data/train/train_multiclass.csv")
    val_df = load_and_filter_data("data/train/val_multiclass.csv")
    test_df = load_and_filter_data("data/train/test_multiclass.csv")

    logging.info(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")

    # 2. Compute Class Weights
    logging.info("Computing class weights")
    unique_labels = np.unique(train_df['label'])
    weights = compute_class_weight(class_weight="balanced", classes=unique_labels, y=train_df['label'])
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    # 3. Convert to HF Datasets
    train_dataset = Dataset.from_pandas(train_df[['text', 'label']], preserve_index=False)
    val_dataset = Dataset.from_pandas(val_df[['text', 'label']], preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df[['text', 'label']], preserve_index=False)

    # 4. Tokenization
    logging.info("Initializing Tokenizer")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=128)

    train_dataset = train_dataset.map(tokenize_function, batched=True)
    val_dataset = val_dataset.map(tokenize_function, batched=True)
    test_dataset = test_dataset.map(tokenize_function, batched=True)

    # Data Collator for dynamic padding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 5. Load Model
    logging.info("Loading distilbert-base-uncased for 6 labels")
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", 
        num_labels=6,
        id2label=ID_TO_LABEL,
        label2id=SCAM_LABEL_MAP
    )
    model.to(device)

    # 6. Custom Trainer with Weighted Loss
    class MultiClassTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            # Apply class weights to cross entropy
            loss_fct = nn.CrossEntropyLoss(weight=class_weights)
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    # 7. Training Configuration
    logging.info("Setting up training arguments")
    training_args = TrainingArguments(
        output_dir="./models/scam_type_checkpoints",
        num_train_epochs=4,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",  # Updated from evaluation_strategy for Transformers 5.x
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none"
    )

    trainer = MultiClassTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer, # Updated for Transformers 5.x compatibility
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    # 8. Train Model
    logging.info("Training Scam Type Classifier (Stage-2)")
    trainer.train()

    # 9. Evaluation
    logging.info("Evaluating on test set")
    eval_results = trainer.predict(test_dataset)
    metrics = eval_results.metrics
    
    print("\n" + "="*30)
    print("Multi-Class Evaluation Results")
    print("="*30)
    print(f"Accuracy:  {metrics.get('test_accuracy', 0):.4f}")
    print(f"Precision: {metrics.get('test_precision', 0):.4f}")
    print(f"Recall:    {metrics.get('test_recall', 0):.4f}")
    print(f"Macro F1:  {metrics.get('test_f1', 0):.4f}")
    
    if metrics.get('test_f1', 0) > 0.97:
        logging.warning("Extremely high F1 score detected. Verify data leakage.")

    # Confusion Matrix
    preds = eval_results.predictions.argmax(-1)
    cm = confusion_matrix(test_df['label'], preds)
    print("\nConfusion Matrix:")
    print(cm)

    # 10. Save Model
    save_dir = "models/scam_type_classifier"
    logging.info(f"Saving model to {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    logging.info("Model saved successfully")

    # 11. Inference Function
    def predict_scam_type(text):
        """Helper for manual inference testing."""
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        pred_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_id].item()
        label = ID_TO_LABEL[pred_id]
        
        return label, confidence

    # 12. Inference Test Examples
    logging.info("Running inference tests")
    test_examples = [
        "Your SBI account KYC expired update immediately http://bankverify.com",
        "Earn 5000 per day work from home part time job apply now",
        "Congratulations! You have won a cash prize of 10000. Claim now at <URL>",
        "Your loan application for 50k is approved. Pay processing fee to collect."
    ]

    print("\n" + "="*30)
    print("Inference Test Examples")
    print("="*30)
    for text in test_examples:
        lbl, conf = predict_scam_type(text)
        print(f"Text: {text}")
        print(f"Prediction: {lbl} (Conf: {conf:.4f})\n")

if __name__ == "__main__":
    main()
