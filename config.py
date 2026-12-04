"""
config.py — Centralized configuration for WatsonX RAG Recipe Agent
"""
import os
from dotenv import load_dotenv

# Load from config.env if present
load_dotenv("config.env")

# ── WatsonX credentials ──────────────────────────────────────────────────────
WATSONX_API_KEY    = os.getenv("WATSONX_API_KEY",    "wn8aazSb_avPsuYosmW3q3S5PiTxBQ4v8wznKKAgrRyf")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID", "5f605694-d57f-4972-bc01-25a021769160")
WATSONX_URL        = os.getenv("WATSONX_URL",        "https://us-south.ml.cloud.ibm.com")

# ── LLM model selection ──────────────────────────────────────────────────────
WATSONX_MODEL_ID   = "ibm/granite-13b-instruct-v2"   # change to any available model

# ── Embedding model (local, no extra API key required) ───────────────────────
EMBEDDING_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"

# ── FAISS vector store path ──────────────────────────────────────────────────
VECTOR_STORE_DIR   = "vector_store"

# ── Upload folder ────────────────────────────────────────────────────────────
UPLOAD_FOLDER      = "uploads"
ALLOWED_EXTENSIONS = {"pdf", "txt", "docx"}

# ── Flask ────────────────────────────────────────────────────────────────────
FLASK_SECRET_KEY   = os.getenv("FLASK_SECRET_KEY", "recipe-rag-secret-2024")
FLASK_PORT         = int(os.getenv("FLASK_PORT", 5000))
FLASK_DEBUG        = os.getenv("FLASK_DEBUG", "False").lower() == "true"

# ── RAG chunk settings ───────────────────────────────────────────────────────
CHUNK_SIZE         = 500
CHUNK_OVERLAP      = 50
TOP_K_RESULTS      = 5
