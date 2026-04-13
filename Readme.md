# ScamShield AI – Multi-Class Scam SMS Detection System with RAG

## Overview
ScamShield AI is an India-focused AI system designed to detect scam SMS messages, classify specific scam types (e.g., phishing, KYC fraud, lottery scams), and provide actionable safety advice using Retrieval-Augmented Generation (RAG).

## Project Architecture
- **NLP Preprocessing**: Cleaning SMS data and standardizing text formats.
- **Weak Supervision Labeling**: Applying heuristics to mass-label unlabeled datasets.
- **Model**: Transformer-based classification model (e.g., DistilBERT/RoBERTa) fine-tuned for scam detection.
- **RAG Pipeline**: Vector database (FAISS/ChromaDB) containing known scam patterns and verified safety guidelines from authorities for contextual advice.
- **Backend REST API**: FastAPI backend to serve the ML models and RAG pipeline.
- **Frontend**: Streamlit or React interface for easy user interaction.

## Folder Structure
- `data/`: Raw and preprocessed SMS datasets.
- `notebooks/`: Jupyter notebooks for data exploration and experimentation.
- `preprocessing/`: Scripts for cleaning and normalizing SMS text.
- `labeling/`: Weak labeling rules and Snorkel scripts.
- `models/`: Model training code, architectures, and saved weights.
- `rag/`: Contains knowledge base texts, embedding generation, and retrieval scripts.
- `api/`: FastAPI backend implementation.
- `evaluation/`: Scripts to compute model metrics (F1-score, Precision, Recall).
- `frontend/`: UI implementation.
- `configs/`: YAML/JSON configuration files for model hyperparameters.
- `scripts/`: General utility scripts (e.g., dataset splitters, scrapers).

## Environment Setup
1. Clone the repository and navigate to the root directory.
2. Initialize and activate a Python virtual environment:
   - **Linux/Mac**: `python3 -m venv venv && source venv/bin/activate`
   - **Windows**: `python -m venv venv` then `venv\Scripts\activate`
3. Install dependencies:
   ```bash
   pip install -r requirements.txt

venv\Scripts\python -m uvicorn api.main:app --reload