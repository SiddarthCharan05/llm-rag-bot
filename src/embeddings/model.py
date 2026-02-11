"""
Embedding model management module.
Handles loading and using sentence transformer models for embeddings.
"""

from sentence_transformers import SentenceTransformer
from ..config import EMBEDDING_MODEL_NAME


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME, verbose: bool = True) -> SentenceTransformer:
    """
    Load a sentence transformer model for generating embeddings.
    
    Args:
        model_name: Name of the model to load
        verbose: Whether to print progress information
        
    Returns:
        Loaded SentenceTransformer model.
    """
    if verbose:
        print("\n🤖 LOADING EMBEDDING MODEL")
        print("=" * 50)
    
    model = SentenceTransformer(model_name)
    
    if verbose:
        print(f"✅ Loaded model: {model_name}")
        print(f"📐 Embedding dimensions: {model.get_sentence_embedding_dimension()}")
    
    return model


def encode_query(query: str, model: SentenceTransformer, verbose: bool = True):
    """
    Encode a query string into an embedding vector.
    
    Args:
        query: Query string to encode
        model: SentenceTransformer model to use
        verbose: Whether to print progress information
        
    Returns:
        Numpy array containing the query embedding.
    """
    # Preprocess query
    cleaned_query = query.lower().strip()
    
    if verbose:
        print(f"📝 Original query: '{query}'")
        print(f"🧹 Cleaned query: '{cleaned_query}'")
    
    # Convert query to embedding
    query_embedding = model.encode([cleaned_query])
    
    if verbose:
        print(f"🔢 Query embedding shape: {query_embedding.shape}")
        print(f"📊 Embedding sample: {query_embedding[0][:5]}...")
    
    return query_embedding[0]

