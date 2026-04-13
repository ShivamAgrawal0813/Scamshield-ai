import pandas as pd
import logging
from pathlib import Path
import re

try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    base_stopwords = set(ENGLISH_STOP_WORDS)
except ImportError:
    base_stopwords = {'a', 'about', 'above', 'across', 'after', 'again', 'against', 'all', 'almost', 'alone', 'along', 'already', 'also', 'although', 'always', 'am', 'among', 'an', 'and', 'another', 'any', 'anyone', 'anything', 'anywhere', 'are', 'around', 'as', 'at', 'back', 'be', 'became', 'because', 'become', 'becomes', 'becoming', 'been', 'before', 'beforehand', 'behind', 'being', 'below', 'beside', 'besides', 'between', 'beyond', 'both', 'bottom', 'but', 'by', 'can', 'cannot', 'could', 'did', 'do', 'does', 'doing', 'done', 'down', 'due', 'during', 'each', 'eight', 'either', 'eleven', 'else', 'elsewhere', 'empty', 'enough', 'even', 'ever', 'every', 'everyone', 'everything', 'everywhere', 'except', 'few', 'fifteen', 'fifty', 'fill', 'first', 'five', 'for', 'former', 'formerly', 'forty', 'found', 'four', 'from', 'front', 'full', 'further', 'get', 'give', 'go', 'had', 'has', 'have', 'he', 'hence', 'her', 'here', 'hereafter', 'hereby', 'herein', 'hereupon', 'hers', 'herself', 'him', 'himself', 'his', 'how', 'however', 'hundred', 'i', 'if', 'in', 'inc', 'indeed', 'into', 'is', 'it', 'its', 'itself', 'last', 'latter', 'latterly', 'least', 'less', 'made', 'many', 'may', 'me', 'meanwhile', 'might', 'mill', 'mine', 'more', 'moreover', 'most', 'mostly', 'move', 'much', 'must', 'my', 'myself', 'name', 'namely', 'neither', 'never', 'nevertheless', 'next', 'nine', 'no', 'nobody', 'none', 'noone', 'nor', 'not', 'nothing', 'nowhere', 'of', 'off', 'often', 'on', 'once', 'one', 'only', 'onto', 'or', 'other', 'others', 'otherwise', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 'part', 'per', 'perhaps', 'please', 'put', 'rather', 're', 'same', 'see', 'seem', 'seemed', 'seeming', 'seems', 'serious', 'several', 'she', 'should', 'show', 'side', 'since', 'sincere', 'six', 'sixty', 'so', 'some', 'somehow', 'someone', 'something', 'sometime', 'sometimes', 'somewhere', 'still', 'such', 'system', 'take', 'ten', 'than', 'that', 'the', 'their', 'them', 'themselves', 'then', 'thence', 'there', 'thereafter', 'thereby', 'therefore', 'therein', 'thereupon', 'these', 'they', 'thick', 'thin', 'third', 'this', 'those', 'though', 'three', 'through', 'throughout', 'thru', 'thus', 'to', 'together', 'too', 'top', 'toward', 'towards', 'twelve', 'twenty', 'two', 'un', 'under', 'until', 'up', 'upon', 'us', 'very', 'via', 'was', 'we', 'well', 'were', 'what', 'whatever', 'when', 'whence', 'whenever', 'where', 'whereafter', 'whereas', 'whereby', 'wherein', 'whereupon', 'wherever', 'whether', 'which', 'while', 'whither', 'who', 'whoever', 'whole', 'whom', 'whose', 'why', 'will', 'with', 'within', 'without', 'would', 'yet', 'you', 'your', 'yours', 'yourself', 'yourselves'}

# Words to preserve as specified by requirements
preserve_words = {'bank', 'loan', 'otp', 'kyc', 'verify', 'claim', 'call', 'click', 'now', 'urgent'}
stopwords = base_stopwords - preserve_words

# Setup logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

def clean_sms(text: str) -> str:
    if not isinstance(text, str):
        return ""
        
    # Step 1: Lowercase Conversion
    text = text.lower()
    
    # Step 2: URL Normalization
    url_pattern = r'(https?://\S+|www\.\S+|bit\.ly\S*|tinyurl\.\S+|t\.co\S*)'
    text = re.sub(url_pattern, ' <URL> ', text)
    
    # Step 3: Phone Number Normalization
    # Matches optional +91 and 10 digit sequences with optional spaces/dashes
    phone_pattern = r'(?:\+?91[\-\s]?)?(?:\b\d{10}\b|\b\d{5}[\-\s]\d{5}\b|\b\d{3}[\-\s]\d{3}[\-\s]\d{4}\b)'
    text = re.sub(phone_pattern, ' <PHONE> ', text)
    
    # Step 3.5: Currency Normalization
    currency_pattern = r'(₹|rs\.?|inr|\$)'
    text = re.sub(currency_pattern, ' money ', text)
    
    # Step 4: Number Normalization
    num_pattern = r'\b\d+\b'
    text = re.sub(num_pattern, ' <NUM> ', text)
    
    # Step 5: Reduce Repeated Characters
    # Normalizes characters repeated more than 2 times
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    
    # Step 6: Remove Noise Symbols
    # Retain alphanumeric, whitespace, '.', '?', '!', '<', '>'
    text = re.sub(r'[^a-zA-Z0-9\s\.\?\!<>]+', ' ', text)
    
    # Step 7: Remove Extra Spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Step 8: Remove English Stopwords
    words = text.split()
    protected_tokens = {"<URL>", "<PHONE>", "<NUM>"}
    cleaned_words = [w for w in words if (w not in stopwords) or (w in protected_tokens)]
    text = " ".join(cleaned_words)
    
    # Step 9: Handle Extremely Long SMS
    if len(text) > 300:
        text = text[:300]
        
    # Step 10: Final Cleanup
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def main():
    logging.info("Loading dataset")
    input_path = Path("data/processed/merged_sms_dataset.csv")
    if not input_path.exists():
        logging.error(f"{input_path} not found")
        return
        
    df = pd.read_csv(input_path)
    
    logging.info("Cleaning SMS messages")
    # Apply preprocessing to text
    df['cleaned_sms'] = df['sms_text'].apply(clean_sms)
    
    # Final output requirement columns
    df = df[['sms_text', 'cleaned_sms', 'binary_label', 'source_dataset']]
    
    # Generate statistics
    total_processed = len(df)
    messages_with_urls = df['cleaned_sms'].str.contains('<URL>').sum()
    messages_with_phones = df['cleaned_sms'].str.contains('<PHONE>').sum()
    messages_with_nums = df['cleaned_sms'].str.contains('<NUM>').sum()
    
    df['cleaned_len'] = df['cleaned_sms'].astype(str).str.len()
    avg_len = df['cleaned_len'].mean()
    max_len = df['cleaned_len'].max()
    df = df.drop(columns=['cleaned_len'])
    
    logging.info("Preprocessing completed")
    
    # Create final output file
    output_path = Path("data/processed/sms_dataset_cleaned.csv")
    df.to_csv(output_path, index=False)
    logging.info("Clean dataset saved")
    
    print("\n==============================")
    print("Preprocessing Statistics")
    print("==============================")
    print(f"Total SMS processed: {total_processed:,}")
    print(f"Messages containing URLs: {messages_with_urls:,}")
    print(f"Messages containing phone numbers: {messages_with_phones:,}")
    print(f"Messages containing numbers: {messages_with_nums:,}")
    print(f"Average cleaned SMS length: {avg_len:.1f}")
    print(f"Max cleaned SMS length: {max_len}")
    print()

if __name__ == "__main__":
    main()
