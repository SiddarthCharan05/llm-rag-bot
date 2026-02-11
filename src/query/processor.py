"""
Query processing and vector search module.
Handles query encoding and similarity search in the vector database.
"""

from typing import List, Dict
import chromadb
from sentence_transformers import SentenceTransformer
from ..embeddings import encode_query
from ..config import DEFAULT_TOP_K


def search_vector_database(
    collection: chromadb.Collection,
    query_embedding,
    top_k: int = DEFAULT_TOP_K,
    verbose: bool = True
) -> List[Dict]:
    """
    Search vector database for relevant document chunks.
    
    Args:
        collection: ChromaDB collection to search
        query_embedding: Query embedding vector
        top_k: Number of top results to return
        verbose: Whether to print progress information
        
    Returns:
        List of search result dictionaries with id, content, metadata, and similarity.
    """
    if verbose:
        print("\n🔍 SECTION 4: VECTOR SEARCH")
        print("=" * 50)
    
    # Perform vector search
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k
    )
    
    if verbose:
        print(f"🎯 Searching for top {top_k} results")
        print(f"📊 Found {len(results['ids'][0])} relevant chunks")
    
    # Process and display results
    search_results = []
    for i, (doc_id, distance, content, metadata) in enumerate(zip(
        results['ids'][0], 
        results['distances'][0], 
        results['documents'][0], 
        results['metadatas'][0]
    )):
        similarity = 1 - distance  # Convert distance to similarity
        search_results.append({
            'id': doc_id,
            'content': content,
            'metadata': metadata,
            'similarity': similarity
        })
        
        if verbose:
            print(f"\n{i+1}. {metadata['title']} (Category: {metadata['category']})")
            print(f"   Similarity: {similarity:.3f}")
            print(f"   Content: {content[:100]}...")
    
    return search_results


def process_query_search(
    query: str,
    collection: chromadb.Collection,
    model: SentenceTransformer,
    verbose: bool = True
) -> tuple:
    """
    Process a user query: encode it and search the vector database.
    
    Args:
        query: User query string
        collection: ChromaDB collection to search
        model: SentenceTransformer model for encoding
        verbose: Whether to print progress information
        
    Returns:
        Tuple of (query_embedding, search_results).
    """
    if verbose:
        print("\n🔍 SECTION 3: QUERY PROCESSING")
        print("=" * 50)
    
    # Encode query
    query_embedding = encode_query(query, model, verbose=verbose)
    
    # Search vector database
    search_results = search_vector_database(collection, query_embedding, verbose=verbose)
    
    return query_embedding, search_results

