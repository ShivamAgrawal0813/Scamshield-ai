import re
import json

URGENCY_WORDS = [
    "urgent", "immediately", "last chance", "final notice",
    "act now", "limited time", "expire today", "blocked", "suspended"
]

FINANCIAL_WORDS = [
    "bank", "account", "kyc", "atm", "debit", "credit",
    "loan", "reward", "cash", "money", "refund", "payment"
]

ACTION_WORDS = [
    "click", "verify", "update", "login", "claim", "apply", "call"
]


def find_keywords(text, keywords):
    """Detect keywords using regex word boundaries."""
    found = []
    for word in keywords:
        pattern = r"\b" + re.escape(word) + r"\b"
        if re.search(pattern, text):
            found.append(word)
    return found


def detect_url(text):
    return "<URL>" in text


def detect_numbers(text):
    return "<NUM>" in text


def generate_explanation(cleaned_sms: str, predicted_scam_type: str):

    text = cleaned_sms.lower()

    reasons = []
    detected_patterns = {
        "urgency": [],
        "financial_terms": [],
        "action_terms": [],
        "contains_url": False,
        "contains_numbers": False
    }

    urgency = find_keywords(text, URGENCY_WORDS)
    financial = find_keywords(text, FINANCIAL_WORDS)
    action = find_keywords(text, ACTION_WORDS)

    if urgency:
        reasons.append("Message contains urgency language often used in scams.")
        detected_patterns["urgency"] = urgency

    if financial:
        reasons.append("Message references financial or banking related terms.")
        detected_patterns["financial_terms"] = financial

    if action:
        reasons.append("Message contains suspicious call-to-action instructions.")
        detected_patterns["action_terms"] = action

    if detect_url(text):
        reasons.append("Message contains a suspicious link.")
        detected_patterns["contains_url"] = True

    if detect_numbers(text):
        reasons.append("Message references numeric values that may indicate payments or rewards.")
        detected_patterns["contains_numbers"] = True

    if not reasons:
        reasons.append(
            f"The classifier detected patterns consistent with {predicted_scam_type} scams."
        )

    return {
        "reasons": reasons,
        "detected_patterns": detected_patterns
    }


if __name__ == "__main__":

    test_sms = [
        ("your sbi kyc expired verify immediately click <URL>", "OTP_Banking_Scam"),
        ("urgent account suspended call now", "OTP_Banking_Scam"),
        ("congratulations you won <NUM> cash reward click <URL>", "Prize_Reward_Scam")
    ]

    for sms, scam_type in test_sms:
        result = generate_explanation(sms, scam_type)

        print("\nSMS:", sms)
        print("Scam Type:", scam_type)
        print(json.dumps(result, indent=2))