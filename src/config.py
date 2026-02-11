"""
Configuration constants for the RAG pipeline.
"""

# Vector Database Configuration
DEFAULT_PERSIST_DIRECTORY = "./chroma_db"
COLLECTION_NAME = "techcorp_policies"
SIMILARITY_METRIC = "cosine"

# Embedding Model Configuration
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Chunking Configuration
CHUNK_SIZE = 200
CHUNK_OVERLAP = 50
CHUNK_SEPARATORS = ["\n\n", "\n", " ", ""]

# Search Configuration
DEFAULT_TOP_K = 3

