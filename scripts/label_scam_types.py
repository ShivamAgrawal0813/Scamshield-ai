import pandas as pd
import logging
from pathlib import Path
import re

# Setup logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

# Keyword sets per class based on priority order
# 1. OTP_Banking_Scam
otp_keywords = [
    r'otp', r'kyc', r'bank', r'account', r'atm', r'debit', r'credit', r'card', 
    r'sbi', r'hdfc', r'icici', r'axis',
    r'blocked', r'suspended', r'expired', r'limited access'
]

# 2. Financial_Scam (Loan, UPI, Investment)
financial_keywords = [
    r'upi', r'collect', r'gpay', r'phonepe', r'paytm', r'payment',
    r'loan', r'emi', r'instant cash', r'personal finance', r'credit limit',
    r'crypto', r'profit', r'investment', r'returns', r'trade', r'bitcoin', r'stock'
]

# 3. Job_Work_Scam
job_keywords = [
    r'job', r'work', r'earn', r'salary', r'income', r'data entry'
]

# 4. Prize_Reward_Scam (Include general spam triggers)
prize_keywords = [
    r'win', r'winner', r'lottery', r'reward', r'prize', r'lucky', r'gift', r'cash',
    r'offer', r'deal', r'discount', r'limited time', r'exclusive', r'free', 
    r'congratulations', r'selected', r'promotion'
]

# 5. Phishing_Link_Scam (Special handling for <URL> non-word boundary)
phishing_keywords = [
    r'click', r'verify', r'login', r'confirm', r'update', 
    r'link', r'access', r'validate', r'secure', r'authenticate'
]

# Rule dictionary mapping category to (Regex Pattern, List of Keywords)
RULES = [
    ("OTP_Banking_Scam", re.compile(r'\b(?:' + '|'.join(otp_keywords) + r')\b', re.IGNORECASE)),
    ("Financial_Scam", re.compile(r'\b(?:' + '|'.join(financial_keywords) + r')\b', re.IGNORECASE)),
    ("Phishing_Link_Scam", re.compile(r'\b(?:' + '|'.join(phishing_keywords) + r')\b|\<URL\>', re.IGNORECASE)),
    ("Job_Work_Scam", re.compile(r'\b(?:' + '|'.join(job_keywords) + r')\b', re.IGNORECASE)),
    ("Prize_Reward_Scam", re.compile(r'\b(?:' + '|'.join(prize_keywords) + r')\b', re.IGNORECASE)),
]

CLASS_IDS = {
    "Legitimate": 0,
    "OTP_Banking_Scam": 1,
    "Financial_Scam": 2,
    "Job_Work_Scam": 3,
    "Prize_Reward_Scam": 4,
    "Phishing_Link_Scam": 5,
    "Other_Scam": 6
}

def assign_label(row):
    # 0 = Legitimate
    if row['binary_label'] == 0:
        return "Legitimate"
        
    text = str(row['cleaned_sms'])
    
    # Priority based matching
    for label, pattern in RULES:
        if pattern.search(text):
            return label
            
    return "Other_Scam"

def process_split(split_name, input_file, output_file):
    logging.info(f"Loading {split_name} dataset")
    if not input_file.exists():
        logging.error(f"{input_file} not found")
        return None
        
    df = pd.read_csv(input_file)
    
    logging.info(f"Applying labeling rules to {split_name} dataset")
    df['scam_label'] = df.apply(assign_label, axis=1)
    df['multi_class_label'] = df['scam_label'].map(CLASS_IDS)
    
    logging.info(f"Saving {split_name} dataset to {output_file}")
    df.to_csv(output_file, index=False)
    
    return df

def print_statistics(df, split_name):
    print(f"\n==============================")
    print(f"{split_name.capitalize()} Distribution")
    print(f"==============================")
    
    total = len(df)
    class_counts = df['scam_label'].value_counts()
    
    for cls in CLASS_IDS.keys():
        count = class_counts.get(cls, 0)
        percentage = (count / total) * 100 if total > 0 else 0
        print(f"{cls}: {count} ({percentage:.1f}%)")
        
    print(f"\nTotal messages: {total}\n")
    
    if split_name == "train":
        print("==============================")
        print("Sample Messages per Class")
        print("==============================")
        for cls in CLASS_IDS.keys():
            if cls == "Legitimate":
                continue
            
            samples = df[df['scam_label'] == cls]
            if not samples.empty:
                print(f"\n[{cls} - 5 Examples]")
                for txt in samples['sms_text'].sample(min(5, len(samples)), random_state=42):
                    print(f" - {txt}")

def main():
    base_dir = Path("data/train")
    splits = ["train", "val", "test"]
    
    for split in splits:
        input_file = base_dir / f"{split}_dataset.csv"
        output_file = base_dir / f"{split}_multiclass.csv"
        
        df = process_split(split, input_file, output_file)
        if df is not None:
            print_statistics(df, split)

if __name__ == "__main__":
    main()
