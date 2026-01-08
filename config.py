# config.py
import os

# ---- LLM Config ----
# IMPORTANT: do NOT hardcode your key in the code.
# Set it in your environment:
#   export GEMINI_API_KEY="your-key"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Role → model mapping (Multi-LLM concept; can still be same provider)
LLM_ROLE_MODELS = {
    "architect": "models/gemini-2.5-pro",
    "technician": "models/gemini-2.5-pro",
    "evaluator": "models/gemini-2.5-pro",
    "critic": "models/gemini-2.5-pro",
    "writer": "models/gemini-2.5-pro",
    "generic": "models/gemini-2.5-pro"
}

# Paths
BASE_EXPERIMENT_DIR = "experiments"
BASE_OUTPUT_DIR = "outputs"
LOG_DIR = "logs"
LLM_LOG_DIR = os.path.join(LOG_DIR, "llm_calls")
KNOWLEDGE_BASE_DIR = "knowledge_base"

# Vector / PDF knowledge
VECTOR_STORE_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "vector_store")
PDF_KNOWLEDGE_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "pdfs")

# Execution
DEFAULT_TIMEOUT_SEC = 300
MAX_IMPROVEMENT_ROUNDS = 5

# Embeddings + ArXiv
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # sentence-transformers model
ARXIV_MAX_RESULTS = 3
