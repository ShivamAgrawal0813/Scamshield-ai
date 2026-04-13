import os
import sys

# Add project root to path for cross-directory imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from rag.retrieval.rag_pipeline import generate_answer

class RAGBridge:
    def __init__(self):
        print("[INFO] RAG Bridge Initialized")

    def get_advice(self, raw_text: str, predicted_scam_type: str):
        """
        Calls existing RAG pipeline to generate grounded advice and reporting info.
        """
        try:
            result = generate_answer(
                sms_text=raw_text, 
                predicted_scam_type=predicted_scam_type
            )
            
            advice = result.get("safety_advice", result.get("answer", "No specific safety advice found."))
            reporting = result.get("reporting_method", "Report directly to cybercrime.gov.in or call 1930.")
            sources = result.get("sources", [])
            
            return advice, reporting, sources
        except Exception as e:
            print(f"[ERROR] RAG Bridge Advice Failure: {e}")
            return ("Error generating advice.", "Report to 1930.", [])

    def get_chat_answer(self, question: str):
        """
        Calls RAG pipeline for general question answering.
        """
        try:
            result = generate_answer(user_question=question)
            answer = result.get("answer", "I couldn't find a specific answer in my knowledge base.")
            sources = result.get("sources", [])
            return answer, sources
        except Exception as e:
            print(f"[ERROR] RAG Bridge Chat Failure: {e}")
            return "I encountered an error while processing your question.", []
