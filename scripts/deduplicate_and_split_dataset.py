import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import logging
import os
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

def main():
    logging.info("Loading dataset")
    input_path = Path("data/processed/sms_dataset_cleaned.csv")
    if not input_path.exists():
        logging.error(f"{input_path} not found")
        return
        
    df = pd.read_csv(input_path)
    total_before = len(df)
    
    logging.info("Removing duplicates")
    # Step 3 - Remove empty or null
    df = df.dropna(subset=['cleaned_sms'])
    df = df[df['cleaned_sms'].astype(str).str.strip() != '']
    
    # Step 2 - Drop duplicates based on cleaned_sms
    df_unique = df.drop_duplicates(subset=['cleaned_sms']).copy()
    
    total_after = len(df_unique)
    duplicates_removed = total_before - total_after
    
    logging.info("Splitting dataset")
    # Train test split (70% train, 30% temp)
    train_unique, temp_unique = train_test_split(
        df_unique, test_size=0.30, random_state=42, stratify=df_unique['binary_label']
    )
    
    # Split temp into val and test (50% each -> 15% / 15% of total)
    val_unique, test_unique = train_test_split(
        temp_unique, test_size=0.50, random_state=42, stratify=temp_unique['binary_label']
    )
    
    logging.info("Verifying no data leakage")
    train_set = set(train_unique['cleaned_sms'])
    val_set = set(val_unique['cleaned_sms'])
    test_set = set(test_unique['cleaned_sms'])
    
    train_val_overlap = len(train_set.intersection(val_set))
    train_test_overlap = len(train_set.intersection(test_set))
    val_test_overlap = len(val_set.intersection(test_set))
    
    if train_val_overlap > 0 or train_test_overlap > 0 or val_test_overlap > 0:
        logging.error("Data leakage detected!")
        return
        
    logging.info("Saving datasets")
    output_dir = Path("data/train")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cols = ['sms_text', 'cleaned_sms', 'binary_label', 'source_dataset']
    train_unique[cols].to_csv(output_dir / "train_dataset.csv", index=False)
    val_unique[cols].to_csv(output_dir / "val_dataset.csv", index=False)
    test_unique[cols].to_csv(output_dir / "test_dataset.csv", index=False)
    
    # Print stats
    print("\n==============================")
    print("Dataset Split Statistics")
    print("==============================")
    print(f"Total rows before deduplication: {total_before}")
    print(f"Rows after deduplication: {total_after}")
    print(f"Duplicates removed: {duplicates_removed}\n")
    
    print(f"Train size: {len(train_unique)}")
    print(f"Validation size: {len(val_unique)}")
    print(f"Test size: {len(test_unique)}\n")
    
    print(f"Train intersection Val : {train_val_overlap}")
    print(f"Train intersection Test : {train_test_overlap}")
    print(f"Val intersection Test : {val_test_overlap}\n")
    
    print("Train Distribution")
    train_counts = train_unique['binary_label'].value_counts()
    print(f"Legitimate: {train_counts.get(0, 0)}")
    print(f"Scam: {train_counts.get(1, 0)}\n")
    
    print("Validation Distribution")
    val_counts = val_unique['binary_label'].value_counts()
    print(f"Legitimate: {val_counts.get(0, 0)}")
    print(f"Scam: {val_counts.get(1, 0)}\n")
    
    print("Test Distribution")
    test_counts = test_unique['binary_label'].value_counts()
    print(f"Legitimate: {test_counts.get(0, 0)}")
    print(f"Scam: {test_counts.get(1, 0)}")

if __name__ == "__main__":
    main()
