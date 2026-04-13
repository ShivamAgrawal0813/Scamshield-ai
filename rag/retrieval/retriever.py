import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load paths
# Load paths from environment or fallback to project structure
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INDEX_DIR = os.getenv("FAISS_INDEX_DIR", os.path.join(PROJECT_ROOT, "rag", "embeddings", "faiss_index"))
INDEX_PATH = os.path.join(INDEX_DIR, "faiss_index.bin")
METADATA_PATH = os.path.join(INDEX_DIR, "metadata.json")

# Global variables for caching
_model = None
_index = None
_metadata = None

def load_resources():
    global _model, _index, _metadata
    if _model is None:
        _model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    if _index is None:
        _index = faiss.read_index(INDEX_PATH)
    if _metadata is None:
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            _metadata = json.load(f)
    return _model, _index, _metadata

# 7. Add Retrieval Debug Mode
DEBUG_RAG = True

def retrieve_context(query, scam_type=None, top_k=3):
    """
    Retrieves the most relevant chunks based on the query.
    Implements:
    - Scam-type guided prioritization
    - Source diversity (max 2 chunks per source)
    - Hybrid retrieval (semantic + keyword boost)
    - Metadata expansion
    """
    model, index, metadata = load_resources()
    
    # 4. Normalize Query Embeddings for cosine similarity
    query_vector = model.encode([query], normalize_embeddings=True).astype('float32')
    
    # 1. Perform FAISS search (retrieving more for re-ranking and diversity)
    search_k = top_k * 5
    similarities, indices = index.search(query_vector, search_k)
    
    # 2. Return Similarity Scores and 3. Handle Invalid FAISS Indices
    initial_results = []
    
    # 3. Implement Hybrid Retrieval (Keyword Boost)
    # keywords = ["otp", "kyc", "bank", "loan", "job", "upi", "link", "phishing"]
    boost_keywords = ["otp", "kyc", "bank", "loan", "job", "upi", "link", "phishing"]
    
    for sim, idx in zip(similarities[0], indices[0]):
        if idx == -1 or idx >= len(metadata):
            continue
            
        chunk = metadata[idx].copy()
        
        # Inner Product for normalized vectors is Cosine Similarity (higher is better)
        score = float(sim)
        
        # Keyword Boost
        # Boost chunks whose source filename or text contains keywords
        source_lower = chunk.get('source', '').lower()
        text_lower = chunk.get('chunk_text', '').lower()
        
        bonus = 0
        for kw in boost_keywords:
            if kw in source_lower or kw in text_lower:
                bonus += 0.05
                break # Only one bonus per chunk
        
        chunk['score'] = score + bonus
        chunk['raw_semantic_score'] = score
        chunk['keyword_bonus'] = bonus
        initial_results.append(chunk)

    # Sort by improved score
    initial_results.sort(key=lambda x: x['score'], reverse=True)

    # 1. Re-rank using scam-type guided retrieval
    prioritized_results = []
    remaining_results = []
    
    if scam_type and scam_type != "Legitimate":
        normalized_scam_type = scam_type.replace("_", " ").lower()
        
        for res in initial_results:
            meta_scam_type = res.get('scam_type', '').lower()
            if normalized_scam_type in meta_scam_type or meta_scam_type in normalized_scam_type:
                prioritized_results.append(res)
            else:
                remaining_results.append(res)
    else:
        remaining_results = initial_results

    # Combine results for diversity filter
    all_potential = prioritized_results + remaining_results
    
    # 2. Add Retrieval Diversity (Top-K + Source Diversity)
    final_results = []
    source_counter = {}
    max_chunks_per_source = 2
    
    for res in all_potential:
        if len(final_results) >= top_k:
            break
            
        source = res.get('source')
        source_count = source_counter.get(source, 0)
        
        if source_count < max_chunks_per_source:
            final_results.append(res)
            source_counter[source] = source_count + 1

    # 7. Add Retrieval Debug Mode
    if DEBUG_RAG:
        print(f"\n[DEBUG RAG] Query: {query}")
        print(f"[DEBUG RAG] Predicted Scam Type: {scam_type}")
        print(f"[DEBUG RAG] Retrieved {len(final_results)} sources:")
        for i, res in enumerate(final_results):
            print(f"  {i+1}. {res['source']} | Final Score: {res['score']:.4f} (Semantic: {res['raw_semantic_score']:.4f}, Bonus: {res['keyword_bonus']:.2f}) | Type: {res.get('document_type')}")
            
    return final_results

if __name__ == "__main__":
    # Test retrieval with new improvements
    test_query = "How to report cyber fraud in India?"
    test_scam_type = "OTP_Banking_Scam"
    context = retrieve_context(test_query, scam_type=test_scam_type)
    
    print("\n" + "="*50)
    print(f"TEST OUTPUT FOR: {test_query}")
    print("="*50)
    for i, res in enumerate(context):
        print(f"\nRESULT {i+1}")
        print(f"Source: {res['source']}")
        print(f"Document Type: {res.get('document_type')}")
        print(f"Score: {res['score']:.4f}")
        print(f"Text Snippet: {res['chunk_text'][:200]}...")
        print("-" * 30)
