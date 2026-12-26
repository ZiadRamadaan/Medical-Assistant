import os

CSV_PATH = os.getenv("CSV_PATH", "data/medquad.csv")
DB_DIR = os.getenv("DB_DIR", "chroma_db")
COLLECTION = "medquad"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.45"))  # cosine distance; tune with evaluate.py
