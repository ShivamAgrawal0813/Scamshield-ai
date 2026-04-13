import os
import json
import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

def load_knowledge_base(directory):
    documents = []
    
    # Document type mapping
    doc_type_mapping = {
        "BEAWARE.txt": "government_guideline",
        "CSA_Booklet.txt": "government_guideline",
        "i4c_handbook_dos_and_don_t_final.txt": "government_guideline",
        "otp_banking_scam.txt": "knowledge",
        "financial_scam.txt": "knowledge",
        "job_work_scam.txt": "knowledge",
        "phishing_link_scam.txt": "knowledge",
        "prize_reward_scam.txt": "knowledge",
        "reporting_india.txt": "reporting_information",
        "Reporting.txt": "reporting_information",
        "UPI_guidelines.txt": "government_guideline",
        "general_scam_awareness.txt": "knowledge"
    }

    for filename in os.listdir(directory):
        if filename.endswith(".txt"):
            path = os.path.join(directory, filename)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
                
            # Infer scam type from filename
            scam_type = filename.replace(".txt", "").replace("_scam", "").replace("_", " ").title()
            
            # 4. Infer document_type
            doc_type = doc_type_mapping.get(filename, "knowledge")
            
            documents.append({
                "content": content,
                "metadata": {
                    "source": filename,
                    "scam_type": scam_type,
                    "document_type": doc_type
                }
            })
    return documents

def chunk_documents(documents):
    # 9. Improve Chunking Strategy
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = []
    for doc in documents:
        split_texts = text_splitter.split_text(doc["content"])
        for i, text in enumerate(split_texts):
            # 4. Extend metadata with chunk_id and document_type
            chunks.append({
                "chunk_text": text,
                "source": doc["metadata"]["source"],
                "scam_type": doc["metadata"]["scam_type"],
                "document_type": doc["metadata"]["document_type"],
                "chunk_id": f"{doc['metadata']['source']}_{i}"
            })
    return chunks

def build_index(chunks, model_name='sentence-transformers/all-MiniLM-L6-v2'):
    print(f"Loading embedding model: {model_name}...")
    model = SentenceTransformer(model_name)
    
    texts = [c["chunk_text"] for c in chunks]
    print(f"Generating embeddings for {len(texts)} chunks...")
    # 8. Normalize embeddings during index creation
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings).astype('float32')
    
    # Create FAISS index
    dimension = embeddings.shape[1]
    # IndexFlatIP with normalized vectors is equivalent to cosine similarity
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    
    return index, embeddings

def save_index(index, chunks, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    index_path = os.path.join(output_dir, "faiss_index.bin")
    faiss.write_index(index, index_path)
    
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)
        
    print(f"Index and metadata saved to {output_dir}")

if __name__ == "__main__":
    KNOWLEDGE_BASE_DIR = r"c:\Users\shiva\Desktop\ScamShield\scamshield-ai\rag\knowledge_base"
    INDEX_OUTPUT_DIR = r"c:\Users\shiva\Desktop\ScamShield\scamshield-ai\rag\embeddings\faiss_index"
    
    print("Loading documents...")
    docs = load_knowledge_base(KNOWLEDGE_BASE_DIR)
    
    print(f"Chunking {len(docs)} documents...")
    chunks = chunk_documents(docs)
    
    index, embeddings = build_index(chunks)
    
    save_index(index, chunks, INDEX_OUTPUT_DIR)
