import pandas as pd
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

def load_india_dataset():
    logging.info("Loading India SMS dataset")
    filepath = Path("data/raw/india_spam_sms.csv")
    if not filepath.exists():
        logging.warning(f"{filepath} not found")
        return pd.DataFrame()
        
    df = pd.read_csv(filepath)
    df.columns = [col.lower() for col in df.columns]
    
    logging.info("Standardizing columns for India SMS dataset")
    # rename 'text' to 'sms_text' and 'label' to 'original_label'
    df = df.rename(columns={'text': 'sms_text', 'label': 'original_label'})
    df['source_dataset'] = 'india_sms'
    df["original_label"] = df["original_label"].astype(str).str.lower().str.strip()
    
    # convert 0/1 to binary format (as 0=ham, 1=spam/scam), or handle string 'ham'/'spam'
    def map_label(x):
        x = str(x).lower().strip()
        if x in ['spam', '1']:
            return 1
        return 0
    df['binary_label'] = df['original_label'].apply(map_label)
    
    return df[['sms_text', 'source_dataset', 'original_label', 'binary_label']]

def load_uci_dataset():
    logging.info("Loading UCI dataset")
    filepath = Path("data/raw/SMSSpamCollection")
    if not filepath.exists():
        logging.warning(f"{filepath} not found")
        return pd.DataFrame()
        
    # Read as tsv
    df = pd.read_csv(filepath, sep='\t', header=None, names=['v1', 'v2'])
    
    logging.info("Standardizing columns for UCI dataset")
    # rename
    df = df.rename(columns={'v2': 'sms_text', 'v1': 'original_label'})
    df['source_dataset'] = 'uci_sms'
    df["original_label"] = df["original_label"].astype(str).str.lower().str.strip()
    
    def map_label(x):
        x = str(x).lower().strip()
        if x in ['spam', '1']:
            return 1
        return 0
    df['binary_label'] = df['original_label'].apply(map_label)
    
    return df[['sms_text', 'source_dataset', 'original_label', 'binary_label']]

def load_smishing_dataset():
    logging.info("Loading Smishing dataset")
    filepath = Path("data/raw/Dataset_5971.csv")
    if not filepath.exists():
        logging.warning(f"{filepath} not found")
        return pd.DataFrame()
        
    df = pd.read_csv(filepath)
    df.columns = [col.lower() for col in df.columns]
    
    logging.info("Standardizing columns for Smishing dataset")
    # rename
    df = df.rename(columns={'text': 'sms_text', 'label': 'original_label'})
    df['source_dataset'] = 'smishing_sms'
    df["original_label"] = df["original_label"].astype(str).str.lower().str.strip()
    
    def map_label(x):
        x = str(x).lower().strip()
        if x in ['spam', 'smishing', '1']:
            return 1
        return 0
    df['binary_label'] = df['original_label'].apply(map_label)
    
    return df[['sms_text', 'source_dataset', 'original_label', 'binary_label']]

def merge_datasets(dfs):
    logging.info("Merging datasets")
    # Concat
    merged_df = pd.concat(dfs, ignore_index=True)
    
    # Strip whitespace, drop nulls, empty
    merged_df = merged_df.dropna(subset=['sms_text', 'binary_label'])
    merged_df['sms_text'] = merged_df['sms_text'].astype(str).str.strip()
    merged_df = merged_df[merged_df['sms_text'] != '']
    
    # Remove very short SMS
    merged_df = merged_df[merged_df["sms_text"].str.len() > 5]
    
    merged_df['binary_label'] = merged_df['binary_label'].astype(int)
    
    # Shuffle dataset
    merged_df = merged_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return merged_df

def print_statistics(df):
    print("\nDataset Statistics\n")
    print(f"Total messages: {len(df):,}\n")
    
    print("Dataset breakdown:")
    for source, count in df['source_dataset'].value_counts().items():
        print(f"{source} -> {count:,}")
        
    print("\nBinary label distribution:")
    label_counts = df['binary_label'].value_counts()
    print(f"Legitimate -> {label_counts.get(0, 0):,}")
    print(f"Scam -> {label_counts.get(1, 0):,}")
    print()

def main():
    india_df = load_india_dataset()
    uci_df = load_uci_dataset()
    smish_df = load_smishing_dataset()
    
    dfs = [df for df in [india_df, uci_df, smish_df] if not df.empty]
    
    if not dfs:
        logging.error("No valid dataframes to merge!")
        return
        
    merged_df = merge_datasets(dfs)
    
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "merged_sms_dataset.csv"
    
    logging.info("Saving merged dataset")
    merged_df.to_csv(output_path, index=False)
    
    print_statistics(merged_df)

if __name__ == "__main__":
    main()
