#!/usr/bin/env python3
"""
Main RAG Pipeline - Core Functionality
======================================

This module contains the core RAG pipeline functionality:
- System initialization
- Query processing through the complete pipeline

TechCorp PolicyCopilot - Complete RAG Pipeline
"""

from typing import Tuple
import chromadb
from sentence_transformers import SentenceTransformer

from .document import load_and_chunk_documents
from .vector import setup_vector_database
from .embeddings import load_embedding_model
from .query import process_query_search
from .response import augment_prompt_with_context, generate_response
from .config import DEFAULT_PERSIST_DIRECTORY


def initialize_rag_system(
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    verbose: bool = True
) -> Tuple[chromadb.Collection, SentenceTransformer]:
    """
    Initialize the RAG system once:
    - Load and chunk documents
    - Setup persistent vector database
    - Load embedding model
    
    Args:
        persist_directory: Directory path for persistent storage
        verbose: Whether to print progress information
        
    Returns:
        Tuple of (collection, model) for reuse.
    """
    if verbose:
        print("\n🚀 INITIALIZING RAG SYSTEM (One-time setup)")
        print("=" * 60)
    
    # Step 1: Load and chunk documents
    chunks = load_and_chunk_documents(verbose=verbose)
    
    # Step 2: Setup persistent vector database
    collection, client = setup_vector_database(chunks, persist_directory, verbose=verbose)
    
    # Step 3: Load embedding model once
    model = load_embedding_model(verbose=verbose)
    
    if verbose:
        print("\n✅ RAG system initialized and ready for queries!")
        print("=" * 60)
    
    return collection, model


def process_query(
    query: str,
    collection: chromadb.Collection,
    model: SentenceTransformer,
    verbose: bool = True
) -> str:
    """
    Process a single query through the RAG pipeline.
    This is the part that runs for each query.
    
    Args:
        query: User query string
        collection: ChromaDB collection
        model: SentenceTransformer model
        verbose: Whether to print progress information
        
    Returns:
        Generated response string.
    """
    if verbose:
        print("\n🚀 PROCESSING QUERY")
        print("=" * 60)
        print(f"❓ User Question: {query}")
        print("=" * 60)
    
    # Step 1: Process user query and search
    query_embedding, search_results = process_query_search(query, collection, model, verbose=verbose)
    
    # Step 2: Augment prompt with context
    augmented_prompt = augment_prompt_with_context(query, search_results, verbose=verbose)
    
    # Step 3: Generate response
    response = generate_response(augmented_prompt, verbose=verbose)
    
    # Display final result
    if verbose:
        print("\n🎉 FINAL RESULT")
        print("=" * 60)
        print(response)
        print("=" * 60)
    
    return response


if __name__ == "__main__":
    """Main execution when run as a script."""
    print("🎯 TechCorp PolicyCopilot - Complete RAG Pipeline Demo")
    print("=" * 60)
    print("This demo shows how all RAG components work together!")
    print("=" * 60)
    
    # Initialize RAG system once (persisted)
    try:
        collection, model = initialize_rag_system()
    except Exception as e:
        print(f"❌ Error initializing RAG system: {e}")
        raise
    
    # Test queries
    test_queries = [
        "What's the reimbursement policy for home office equipment?",
        "Can I get money back for buying a desk?",
        "How much can I claim for my home office?",
        "What's the travel expense policy?",
        "How many vacation days do I get?"
    ]
    
    # Process each query (only query processing runs multiple times)
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*60}")
        print(f"DEMO {i}: {query}")
        print(f"{'='*60}")
        
        try:
            process_query(query, collection, model)
        except Exception as e:
            print(f"❌ Error in demo {i}: {e}")
        
        if i < len(test_queries):
            input("\nPress Enter to continue to next demo...")
    
    print("\n🎉 All demos completed!")
    print("You've seen how the complete RAG pipeline works!")
    print("💡 Note: Vector database is persisted - re-running will skip re-indexing!")

