import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import logging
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

def load_data(file_path):
    # Step 1: Load Dataset
    df = pd.read_csv(file_path)
    # Ensure necessary columns are present and drop nulls from text
    df = df[['cleaned_sms', 'binary_label']].dropna(subset=['cleaned_sms'])
    df = df.rename(columns={'cleaned_sms': 'text', 'binary_label': 'label'})
    return df

def compute_metrics(pred):
    # Step 9: Metrics parsing function for Trainer
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    set_seed(42)  # Consistency

    logging.info("Loading datasets")
    train_df = load_data("data/train/train_dataset.csv")
    val_df = load_data("data/train/val_dataset.csv")
    test_df = load_data("data/train/test_dataset.csv")

    logging.info("Computing class weights")
    # Step 2: Compute Class Weights
    classes = np.unique(train_df['label'])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_df['label'])
    class_weights = torch.tensor(weights, dtype=torch.float32)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    class_weights = class_weights.to(device)

    logging.info("Converting Dataset to HuggingFace Format")
    # Step 3: Convert Dataset to HuggingFace Format
    train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
    val_dataset = Dataset.from_pandas(val_df, preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df, preserve_index=False)

    logging.info("Initializing Tokenization")
    # Step 4: Tokenization
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=128)

    train_dataset = train_dataset.map(tokenize_function, batched=True)
    val_dataset = val_dataset.map(tokenize_function, batched=True)
    test_dataset = test_dataset.map(tokenize_function, batched=True)

    # Step 5: Data Collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    logging.info("Loading Pretrained Model")
    # Step 6: Load Model
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    model.to(device)

    # Step 7: Custom Trainer for Class Weights
    class CustomTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
            # Overriding compute_loss
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            # CrossEntropyLoss built-in with explicitly computed inverted class weight factors
            loss_fct = nn.CrossEntropyLoss(weight=class_weights)
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    logging.info("Setting Training Configuration")
    # Step 8: Training Configuration
    training_args = TrainingArguments(
        output_dir="./models/checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        eval_strategy="epoch", # Updated to eval_strategy for compatibility with newer transformers versions
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none"  # Prevent wandb/tensorboard spam
    )

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_metrics
    )

    logging.info("Training Scam Detector Model")
    try:
        # Step 10: Train Model
        trainer.train()
    except Exception as e:
        logging.error(f"Training generation error: {e}")
        return

    logging.info("Evaluating Model")
    # Step 11: Evaluation
    predictions = trainer.predict(test_dataset)
    metrics = predictions.metrics
    
    print("\nEvaluation Results")
    print(f"Accuracy:  {metrics.get('test_accuracy', 0):.4f}")
    print(f"Precision: {metrics.get('test_precision', 0):.4f}")
    print(f"Recall:    {metrics.get('test_recall', 0):.4f}")
    print(f"F1 Score:  {metrics.get('test_f1', 0):.4f}")
    
    if metrics.get('test_f1', 0) > 0.99:
        logging.warning("F1 Score is extremely high. Please verify no dataset leakage exists.")

    preds_labels = predictions.predictions.argmax(-1)
    cm = confusion_matrix(test_df['label'], preds_labels)
    print("\nConfusion Matrix:")
    print(cm)

    # Step 12: Save Model
    logging.info("Saving Model")
    save_path = Path("models/binary_scam_detector")
    save_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    logging.info("Model saved successfully")

    # Step 13: Inference Function
    def predict_sms(text):
        """Helper to run a new text string through the fully trained, padded model."""
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        prob = probs[0][1].item()
        prediction = "Scam" if prob > 0.5 else "Legitimate"
        return {"prediction": prediction, "probability": prob}

    # Step 14: Example Predictions
    print("\nInference Output Examples:")
    examples = [
        "Your SBI account KYC expired update immediately http://bankverify.com",
        "Swiggy: Your order has been delivered successfully"
    ]
    
    for ex in examples:
        res = predict_sms(ex)
        print(f"\nText: {ex}\nPrediction: {res['prediction']} (Prob: {res['probability']:.4f})")

if __name__ == "__main__":
    main()
