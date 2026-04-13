import os
import json
from dotenv import load_dotenv
try:
    from .retriever import retrieve_context
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from retriever import retrieve_context
except Exception:
    from retriever import retrieve_context

# Load environment variables from .env
load_dotenv()

# 5. Improved Prompt Engineering
PROMPT_TEMPLATE = """You are a cybersecurity assistant specializing in detecting scam SMS messages in India.

Use the provided knowledge context to answer the user.

Your responses must be grounded in the retrieved knowledge.

If an SMS message is provided:
1. Determine whether the message is a scam or legitimate.
2. If scam, identify the scam type.
3. Explain why the message is suspicious.
4. Provide safety advice.
5. Provide reporting guidance if relevant.

If the user asks a general question:
Answer the question clearly using the knowledge base.

Knowledge Context:
{retrieved_chunks}

User Question:
{user_question}

SMS Message:
{sms_text}

Respond clearly and concisely.
"""

def get_llm_response(prompt, is_json=False):
    """
    Calls Gemini API to generate a response.
    """
    google_key = os.getenv("google_key") or os.getenv("GOOGLE_API_KEY")
    if google_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=google_key)
            model = genai.GenerativeModel("models/gemini-2.5-flash")
            
            # If JSON is requested, we can use generation_config
            config = {}
            if is_json:
                config = {"response_mime_type": "application/json"}
                
            response = model.generate_content(prompt, generation_config=config)
            return response.text
        except Exception as e:
            return f"Error: {str(e)}"
    else:
        return "Error: API Key not found."

def generate_answer(user_question=None, sms_text=None, predicted_scam_type=None):
    """
    Main RAG Pipeline function with improved Query Construction and Structured Output.
    """
    # 1. Improve Retrieval Query Construction
    if sms_text:
        mode = "sms_analysis"
        query = f"""
Analyze scam related information.

SMS Message:
{sms_text}

Predicted Scam Type:
{predicted_scam_type or 'Unknown'}
"""
    else:
        mode = "question_answering"
        query = user_question

    # Step 1: Vector Retrieval (Now with Diversity, Hybrid Boost, and Metadata)
    retrieved_chunks = retrieve_context(query, scam_type=predicted_scam_type)
    
    # 10. Add Knowledge Source Tags (available in chunk metadata)
    context_text = "\n\n".join([
        f"Source: {c['source']} [Type: {c.get('document_type', 'N/A')}]\n{c['chunk_text']}" 
        for c in retrieved_chunks
    ])
    
    # Step 2: LLM Generation with Structured Prompt
    prompt = PROMPT_TEMPLATE.format(
        retrieved_chunks=context_text,
        user_question=user_question or "N/A",
        sms_text=sms_text or "N/A"
    )
    
    # 6. Add Structured Output for SMS Mode
    is_json_requested = (mode == "sms_analysis")
    if is_json_requested:
        prompt += "\n\nCRITICAL: Return ONLY a valid JSON object with keys: is_scam, scam_type, explanation, safety_advice, reporting_method."

    llm_output = get_llm_response(prompt, is_json=is_json_requested)
    
    # Step 3: Format Output
    if is_json_requested:
        try:
            # Parse JSON to integrate with metadata
            result = json.loads(llm_output)
            result["sources"] = list(set([c['source'] for c in retrieved_chunks]))
            result["mode"] = mode
            return result
        except:
            # Fallback if JSON parsing fails
            return {
                "mode": mode,
                "answer": llm_output,
                "sources": list(set([c['source'] for c in retrieved_chunks]))
            }
    else:
        return {
            "mode": mode,
            "answer": llm_output,
            "sources": list(set([c['source'] for c in retrieved_chunks]))
        }

if __name__ == "__main__":
    # Example 1: SMS Analysis
    print("--- Testing SMS Analysis Mode (Production Grade) ---")
    sms = "Your SBI account KYC expired. Update immediately: http://sbi-update-verify.com"
    result_sms = generate_answer(sms_text=sms, predicted_scam_type="OTP_Banking_Scam")
    print("\nFINAL OUTPUT:")
    print(json.dumps(result_sms, indent=2))
    
    print("\n--- Testing Question Answering Mode (Production Grade) ---")
    question = "How can I report cyber fraud in India?"
    result_qa = generate_answer(user_question=question)
    print("\nFINAL OUTPUT:")
    print(json.dumps(result_qa, indent=2))
