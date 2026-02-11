"""
Vector database operations module.
Handles ChromaDB setup, document storage, and retrieval.
"""

from typing import List, Dict, Tuple
import chromadb
from ..config import COLLECTION_NAME, SIMILARITY_METRIC, DEFAULT_PERSIST_DIRECTORY


def setup_vector_database(
    chunks: List[Dict], 
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    verbose: bool = True
) -> Tuple[chromadb.Collection, chromadb.PersistentClient]:
    """
    Set up ChromaDB vector database and store document chunks.
    Uses persistent storage so data persists between runs.
    
    Args:
        chunks: List of chunk dictionaries to store
        persist_directory: Directory path for persistent storage
        verbose: Whether to print progress information
        
    Returns:
        Tuple of (collection, client) for the vector database.
    """
    if verbose:
        print("\n🗄️ SECTION 2: VECTOR DATABASE SETUP")
        print("=" * 50)
    
    # Initialize ChromaDB client with persistent storage
    client = chromadb.PersistentClient(path=persist_directory)
    
    # Create or get collection
    try:
        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": SIMILARITY_METRIC}
        )
        if verbose:
            print(f"🗄️ Created new collection: {collection.name}")
    except Exception:
        # Collection already exists, get it
        collection = client.get_collection(COLLECTION_NAME)
        if verbose:
            print(f"🗄️ Using existing collection: {collection.name}")
    
    if verbose:
        print(f"📊 Similarity metric: {SIMILARITY_METRIC}")
    
    # Prepare data for storage
    ids = [chunk["id"] for chunk in chunks]
    documents = [chunk["content"] for chunk in chunks]
    metadatas = [
        {
            "title": chunk["title"], 
            "category": chunk["category"], 
            "source": chunk["source_doc"]
        } 
        for chunk in chunks
    ]
    
    # Add documents to collection only if it's empty
    if collection.count() == 0:
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )
        if verbose:
            print(f"✅ Stored {len(chunks)} chunks in vector database")
    else:
        if verbose:
            print(f"✅ Collection already contains {collection.count()} chunks (skipping re-indexing)")
    
    if verbose:
        print(f"📈 Collection count: {collection.count()}")
    
    return collection, client


def get_collection(
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    verbose: bool = True
) -> chromadb.Collection:
    """
    Get an existing collection from the persistent database.
    
    Args:
        persist_directory: Directory path for persistent storage
        verbose: Whether to print progress information
        
    Returns:
        ChromaDB collection object.
    """
    client = chromadb.PersistentClient(path=persist_directory)
    collection = client.get_collection(COLLECTION_NAME)
    
    if verbose:
        print(f"📂 Loaded collection: {collection.name} ({collection.count()} chunks)")
    
    return collection

