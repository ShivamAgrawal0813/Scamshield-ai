import re
import torch
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINARY_MODEL_PATH = os.path.join(BASE_DIR, "models", "binary_scam_detector")
CLASSIFIER_MODEL_PATH = os.path.join(BASE_DIR, "models", "scam_type_classifier")

# Preprocessing Constants
STOPWORDS = set(['a', 'about', 'above', 'across', 'after', 'again', 'against', 'all', 'almost', 'alone', 'along', 'already', 'also', 'although', 'always', 'am', 'among', 'an', 'and', 'another', 'any', 'anyone', 'anything', 'anywhere', 'are', 'around', 'as', 'at', 'back', 'be', 'became', 'because', 'become', 'becomes', 'becoming', 'been', 'before', 'beforehand', 'behind', 'being', 'below', 'beside', 'besides', 'between', 'beyond', 'both', 'bottom', 'but', 'by', 'can', 'cannot', 'could', 'did', 'do', 'does', 'doing', 'done', 'down', 'due', 'during', 'each', 'eight', 'either', 'eleven', 'else', 'elsewhere', 'empty', 'enough', 'even', 'ever', 'every', 'everyone', 'everything', 'everywhere', 'except', 'few', 'fifteen', 'fifty', 'fill', 'first', 'five', 'for', 'former', 'formerly', 'forty', 'found', 'four', 'from', 'front', 'full', 'further', 'get', 'give', 'go', 'had', 'has', 'have', 'he', 'hence', 'her', 'here', 'hereafter', 'hereby', 'herein', 'hereupon', 'hers', 'herself', 'him', 'himself', 'his', 'how', 'however', 'hundred', 'i', 'if', 'in', 'inc', 'indeed', 'into', 'is', 'it', 'its', 'itself', 'last', 'latter', 'latterly', 'least', 'less', 'made', 'many', 'may', 'me', 'meanwhile', 'might', 'mill', 'mine', 'more', 'moreover', 'most', 'mostly', 'move', 'much', 'must', 'my', 'myself', 'name', 'namely', 'neither', 'never', 'nevertheless', 'next', 'nine', 'no', 'nobody', 'none', 'noone', 'nor', 'not', 'nothing', 'nowhere', 'of', 'off', 'often', 'on', 'once', 'one', 'only', 'onto', 'or', 'other', 'others', 'otherwise', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 'part', 'per', 'perhaps', 'put', 'rather', 're', 'same', 'see', 'seem', 'seemed', 'seeming', 'seems', 'serious', 'several', 'she', 'should', 'show', 'side', 'since', 'sincere', 'six', 'sixty', 'so', 'some', 'somehow', 'someone', 'something', 'sometime', 'sometimes', 'somewhere', 'still', 'such', 'take', 'ten', 'than', 'that', 'the', 'their', 'them', 'themselves', 'then', 'thence', 'there', 'thereafter', 'thereby', 'therefore', 'therein', 'thereupon', 'these', 'they', 'thick', 'thin', 'third', 'this', 'those', 'though', 'three', 'through', 'throughout', 'thru', 'thus', 'to', 'together', 'too', 'top', 'toward', 'towards', 'twelve', 'twenty', 'two', 'un', 'under', 'until', 'up', 'upon', 'us', 'very', 'via', 'was', 'we', 'well', 'were', 'what', 'whatever', 'when', 'whence', 'whenever', 'where', 'whereafter', 'whereas', 'whereby', 'wherein', 'whereupon', 'wherever', 'whether', 'which', 'while', 'whither', 'who', 'whoever', 'whole', 'whom', 'whose', 'why', 'will', 'with', 'within', 'without', 'would', 'yet', 'you', 'your', 'yours', 'yourself', 'yourselves'])
PRESERVE_WORDS = {'bank', 'loan', 'otp', 'kyc', 'verify', 'claim', 'call', 'click', 'now', 'urgent'}
STOPS = STOPWORDS - PRESERVE_WORDS

class ScamPredictor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Initializing Predictor on {self.device}")
        
        # Load models
        self.tokenizer = AutoTokenizer.from_pretrained(BINARY_MODEL_PATH)
        self.binary_model = AutoModelForSequenceClassification.from_pretrained(BINARY_MODEL_PATH).to(self.device)
        self.classifier_model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER_MODEL_PATH).to(self.device)
        
        self.binary_model.eval()
        self.classifier_model.eval()

    def clean_sms(self, text: str) -> str:
        """Ported preprocessing from preprocess_sms_dataset.py"""
        text = str(text).lower()
        # URL Normalization
        url_pattern = r'(https?://\S+|www\.\S+|bit\.ly\S*|tinyurl\.\S+|t\.co\S*)'
        text = re.sub(url_pattern, ' <URL> ', text)
        # Phone Number Normalization
        phone_pattern = r'(?:\+?91[\-\s]?)?(?:\b\d{10}\b|\b\d{5}[\-\s]\d{5}\b|\b\d{3}[\-\s]\d{3}[\-\s]\d{4}\b)'
        text = re.sub(phone_pattern, ' <PHONE> ', text)
        # Currency
        text = re.sub(r'(₹|rs\.?|inr|\$)', ' money ', text)
        # Number Normalization
        text = re.sub(r'\b\d+\b', ' <NUM> ', text)
        # Repeated chars
        text = re.sub(r'(.)\1{2,}', r'\1\1', text)
        # Symbols
        text = re.sub(r'[^a-zA-Z0-9\s\.\?\!<>]+', ' ', text)
        # Extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        # Stopwords
        words = text.split()
        cleaned = [w for w in words if (w not in STOPS) or (w in {"<URL>", "<PHONE>", "<NUM>"})]
        return " ".join(cleaned)[:300]

    def get_explanations(self, text: str) -> list:
        """Explainability Layer: Rule-based indicator detection."""
        explanations = []
        text_lower = text.lower()
        
        # Urgency
        urgency_patterns = ["urgent", "immediately", "last chance", "expire", "action required", "within 24 hours"]
        if any(p in text_lower for p in urgency_patterns):
            explanations.append("Detected urgency or time-sensitive pressure language.")
            
        # Financial / KYC
        fin_patterns = ["bank", "loan", "kyc", "account", "pan card", "sbi", "hdfc", "icici", "customer care"]
        if any(p in text_lower for p in fin_patterns):
            explanations.append("Detected banking or financial service keywords.")
            
        # Suspicious CTA
        cta_patterns = ["click here", "verify now", "update account", "claim price", "claim reward"]
        if any(p in text_lower for p in cta_patterns):
            explanations.append("Detected common scam call-to-action phrases.")
            
        # URL detection (pre-normalization or post)
        if "<url>" in text_lower or re.search(r'https?://\S+', text_lower):
            explanations.append("Contains a suspicious external link.")
            
        # Lottery/Reward
        reward_patterns = ["won", "lottery", "gift card", "reward", "prize", "jackpot"]
        if any(p in text_lower for p in reward_patterns):
            explanations.append("Detected prize or reward-based scam language.")

        return explanations

    def predict(self, raw_text: str):
        cleaned_text = self.clean_sms(raw_text)
        
        # Tokenize
        inputs = self.tokenizer(cleaned_text, return_tensors="pt", truncation=True, max_length=128, padding=True).to(self.device)
        
        # 1. Binary Prediction
        with torch.no_grad():
            binary_outputs = self.binary_model(**inputs)
            binary_probs = torch.nn.functional.softmax(binary_outputs.logits, dim=-1)
            binary_pred = torch.argmax(binary_probs, dim=-1).item()
            binary_conf = binary_probs[0][binary_pred].item()

        if binary_pred == 0:  # Legitimate
            return {
                "scam_detected": False,
                "scam_type": "Legitimate",
                "confidence": binary_conf,
                "explanation": [],
                "advice": "This message appears safe. Always be cautious with unknown senders.",
                "reporting": "No action needed.",
                "sources": []
            }
        
        # 2. Multi-Class Prediction (if Scam)
        with torch.no_grad():
            multi_outputs = self.classifier_model(**inputs)
            multi_probs = torch.nn.functional.softmax(multi_outputs.logits, dim=-1)
            multi_pred_id = torch.argmax(multi_probs, dim=-1).item()
            multi_conf = multi_probs[0][multi_pred_id].item()
            
            # Map index to label
            id2label = self.classifier_model.config.id2label
            scam_type = id2label[multi_pred_id]

        # 3. Rule-based Explanations
        explanations = self.get_explanations(raw_text)
        
        return {
            "scam_detected": True,
            "scam_type": scam_type,
            "confidence": multi_conf,
            "explanation": explanations,
            "raw_text": raw_text # Pass for RAG query
        }
