import os

# Paths
DATA_PATH = os.getenv("DATA_PATH", "data")
CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma")

# Embedding model (HuggingFace or SentenceTransformers)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Ollama model name
LLM_MODEL = "llama3.2:latest"
