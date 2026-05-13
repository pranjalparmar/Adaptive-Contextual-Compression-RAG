import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DOCS_DIR = os.path.join(DATA_DIR, "docs")
DB_PATH = os.path.join(DATA_DIR, "acc_rag.db")
INDEX_PATH = os.path.join(DATA_DIR, "vector_store")

# --- Model Settings ---

# 1. THE "BRAIN" (Reasoning & Final Answer)
# High quality, slower. Used only once at the end.
REASONING_REPO = "TheBloke/Mistral-7B-Instruct-v0.2-GGUF"
REASONING_FILE = "mistral-7b-instruct-v0.2.Q4_K_M.gguf"

# 2. THE "WORKER" (Indexing, Summarizing, Selection)
# We use Qwen2.5-1.5B-Instruct.
FAST_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
FAST_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

# 3. THE "EYES" (Vision / Diagram Reading)
# UPDATED: Using 'bartowski' repo which reliably hosts these GGUFs
VISION_REPO = "bartowski/Qwen2-VL-2B-Instruct-GGUF"
VISION_FILE = "Qwen2-VL-2B-Instruct-Q4_K_M.gguf"
VISION_CLIP = "mmproj-Qwen2-VL-2B-Instruct-f16.gguf" # The 'Projector' file

# Embedding Model (State-of-the-art retrieval)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# --- Parameters ---
CTX_SIZE = 4096
CHUNK_SIZE = 3000
CHUNK_OVERLAP = 200

os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(INDEX_PATH, exist_ok=True)
