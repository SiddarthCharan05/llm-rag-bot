"""
Complete RAG Pipeline Package
==============================

A modular RAG (Retrieval-Augmented Generation) system for document
question-answering with persistent vector storage.
"""

from .main import initialize_rag_system, process_query
from .document import load_and_chunk_documents, chunk_documents, load_sample_documents
from .vector import setup_vector_database, get_collection
from .embeddings import load_embedding_model, encode_query
from .query import search_vector_database, process_query_search
from .response import augment_prompt_with_context, generate_response

__version__ = "1.0.0"
__all__ = [
    "initialize_rag_system",
    "process_query",
    "load_and_chunk_documents",
    "chunk_documents",
    "load_sample_documents",
    "setup_vector_database",
    "get_collection",
    "load_embedding_model",
    "encode_query",
    "search_vector_database",
    "process_query_search",
    "augment_prompt_with_context",
    "generate_response",
]
