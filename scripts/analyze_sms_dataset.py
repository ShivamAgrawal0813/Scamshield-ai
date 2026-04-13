import pandas as pd
import logging
from pathlib import Path
import re
from collections import Counter

# Setup logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

def load_dataset():
    logging.info("Loading merged dataset")
    filepath = Path("data/processed/merged_sms_dataset.csv")
    if not filepath.exists():
        logging.error(f"{filepath} not found")
        return pd.DataFrame()
    return pd.read_csv(filepath)

def compute_dataset_statistics(df, report_data):
    logging.info("Computing dataset statistics")
    report_data['total_sms'] = len(df)
    
    label_counts = df['binary_label'].value_counts()
    report_data['legitimate_count'] = label_counts.get(0, 0)
    report_data['scam_count'] = label_counts.get(1, 0)
    
    report_data['source_counts'] = dict(df['source_dataset'].value_counts())
    
    report_data['duplicates'] = df["sms_text"].duplicated().sum()

def analyze_sms_length(df, report_data):
    logging.info("Performing SMS length analysis")
    df['sms_length'] = df['sms_text'].astype(str).str.len()
    
    report_data['sms_min_len'] = df['sms_length'].min()
    report_data['sms_max_len'] = df['sms_length'].max()
    report_data['sms_avg_len'] = df['sms_length'].mean()
    report_data['sms_median_len'] = df['sms_length'].median()
    return df

def analyze_token_length(df, report_data):
    logging.info("Performing Token length analysis")
    df['token_length'] = df['sms_text'].astype(str).apply(lambda x: len(x.split()))
    
    report_data['token_min_len'] = df['token_length'].min()
    report_data['token_max_len'] = df['token_length'].max()
    report_data['token_avg_len'] = df['token_length'].mean()
    report_data['token_median_len'] = df['token_length'].median()
    return df

def detect_urls(df, report_data):
    logging.info("Detecting URL patterns")
    url_pattern = re.compile(r'http|https|www|bit\.ly|tinyurl', re.IGNORECASE)
    
    df['has_url'] = df['sms_text'].astype(str).str.contains(url_pattern)
    
    messages_with_url = df['has_url'].sum()
    report_data['url_count'] = messages_with_url
    report_data['url_percentage'] = (messages_with_url / len(df)) * 100 if len(df) > 0 else 0
    
    report_data['url_in_scam'] = df[(df['has_url'] == True) & (df['binary_label'] == 1)].shape[0]
    report_data['url_in_legit'] = df[(df['has_url'] == True) & (df['binary_label'] == 0)].shape[0]
    
    return df

def detect_phone_numbers(df, report_data):
    logging.info("Detecting phone numbers")
    phone_pattern = re.compile(r'\d{10}')
    
    df['has_phone_number'] = df['sms_text'].astype(str).str.contains(phone_pattern)
    report_data['phone_number_count'] = df['has_phone_number'].sum()
    
    return df

def extract_scam_keywords(df, report_data):
    logging.info("Extracting top scam keywords")
    scam_df = df[df["binary_label"] == 1]
    
    stopwords = {'the', 'a', 'an', 'and', 'to', 'is', 'you', 'your', 'for', 'of', 'in', 'on', 'with', 'this', 'that', 'it', 'at', 'from', 'we', 'are'}
    
    words = []
    for text in scam_df['sms_text'].astype(str):
        # Tokenize by finding alpha-numeric chunks
        tokens = re.findall(r'\b[a-z]{2,}\b', text.lower())
        words.extend([word for word in tokens if word not in stopwords])
        
    keyword_freq = Counter(words)
    report_data['top_scam_keywords'] = keyword_freq.most_common(20)

def detect_urgency_words(df, report_data):
    logging.info("Detecting urgency terms")
    urgency_terms = ['urgent', 'immediately', 'now', 'last chance', 'limited time']
    urgency_pattern = re.compile(r'\b(?:' + '|'.join(urgency_terms) + r')\b', re.IGNORECASE)
    
    scam_df = df[df["binary_label"] == 1]
    scam_urgency_count = scam_df['sms_text'].astype(str).str.contains(urgency_pattern).sum()
    
    report_data['scam_urgency_count'] = scam_urgency_count

def generate_report(report_data):
    logging.info("Generating analysis report")
    print("\n" + "="*30)
    print("Dataset Analysis Report")
    print("="*30)
    print(f"\nTotal SMS: {report_data.get('total_sms', 0):,}")
    
    print("\nLabel Distribution")
    print("-" * 18)
    print(f"Legitimate: {report_data.get('legitimate_count', 0):,}")
    print(f"Scam: {report_data.get('scam_count', 0):,}")
    
    print("\nDataset Sources")
    print("-" * 15)
    for source, count in report_data.get('source_counts', {}).items():
        print(f"{source}: {count:,}")
        
    print("\nDuplicate Messages")
    print("-" * 18)
    print(f"Duplicates: {report_data.get('duplicates', 0):,}")
    
    print("\nSMS Length Statistics")
    print("-" * 21)
    print(f"Min Length: {report_data.get('sms_min_len', 0)}")
    print(f"Max Length: {report_data.get('sms_max_len', 0)}")
    print(f"Average Length: {report_data.get('sms_avg_len', 0):.1f}")
    print(f"Median Length: {report_data.get('sms_median_len', 0)}")

    print("\nToken Length Statistics")
    print("-" * 23)
    print(f"Min Tokens: {report_data.get('token_min_len', 0)}")
    print(f"Max Tokens: {report_data.get('token_max_len', 0)}")
    print(f"Average Tokens: {report_data.get('token_avg_len', 0):.1f}")
    print(f"Median Tokens: {report_data.get('token_median_len', 0)}")
    
    print("\nURL Analysis")
    print("-" * 12)
    print(f"Messages with URLs: {report_data.get('url_count', 0):,}")
    print(f"Percentage: {report_data.get('url_percentage', 0):.1f}%")
    print(f"URLs in scam messages: {report_data.get('url_in_scam', 0):,}")
    print(f"URLs in legitimate messages: {report_data.get('url_in_legit', 0):,}")
    
    print("\nPhone Number Analysis")
    print("-" * 21)
    print(f"SMS containing phone numbers: {report_data.get('phone_number_count', 0):,}")
    
    print("\nUrgency Word Analysis")
    print("-" * 21)
    print(f"Scam Messages with Urgency Language: {report_data.get('scam_urgency_count', 0):,}")
    
    print("\nTop Scam Keywords")
    print("-" * 17)
    for word, count in report_data.get('top_scam_keywords', []):
        print(word)

def main():
    df = load_dataset()
    if df.empty:
        return
        
    report_data = {}
    
    compute_dataset_statistics(df, report_data)
    df = analyze_sms_length(df, report_data)
    df = analyze_token_length(df, report_data)
    df = detect_urls(df, report_data)
    df = detect_phone_numbers(df, report_data)
    extract_scam_keywords(df, report_data)
    detect_urgency_words(df, report_data)
    
    generate_report(report_data)

if __name__ == "__main__":
    main()
