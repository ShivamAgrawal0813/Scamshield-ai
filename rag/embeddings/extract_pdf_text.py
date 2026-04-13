import fitz  # PyMuPDF
import os
import re

def clean_text(text):
    """
    Cleans the extracted text by:
    - removing extra line breaks
    - trimming whitespace
    - removing page numbers and common headers (basic heuristic)
    """
    # Remove extra line breaks and replace with space
    text = re.sub(r'\n+', '\n', text)
    
    # Remove page numbers (simple digits on a line by themselves)
    text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
    
    # Trim whitespace from each line
    lines = [line.strip() for line in text.split('\n')]
    
    # Remove empty lines
    lines = [line for line in lines if line]
    
    return '\n'.join(lines)

def extract_text_from_pdfs(pdf_dir, output_dir):
    pdf_files = [
        "BEAWARE.pdf",
        "CSA_Booklet.pdf",
        "i4c_handbook_dos_and_don_t_final.pdf"
    ]
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    for pdf_name in pdf_files:
        pdf_path = os.path.join(pdf_dir, pdf_name)
        if not os.path.exists(pdf_path):
            print(f"Warning: {pdf_path} not found.")
            continue
            
        print(f"Extracting text from {pdf_name}...")
        doc = fitz.open(pdf_path)
        full_text = ""
        
        for page in doc:
            full_text += page.get_text()
            
        cleaned_text = clean_text(full_text)
        
        output_name = pdf_name.replace(".pdf", ".txt")
        output_path = os.path.join(output_dir, output_name)
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(cleaned_text)
            
        print(f"Saved cleaned text to {output_path}")

if __name__ == "__main__":
    KNOWLEDGE_BASE_DIR = r"c:\Users\shiva\Desktop\ScamShield\scamshield-ai\rag\knowledge_base"
    extract_text_from_pdfs(KNOWLEDGE_BASE_DIR, KNOWLEDGE_BASE_DIR)
