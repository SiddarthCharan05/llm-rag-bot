"""
Document loading and chunking module.
Handles loading documents and splitting them into chunks for better retrieval.
"""

from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter
from ..config import CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_SEPARATORS


def load_sample_documents() -> List[Dict]:
    """
    Load sample policy documents.
    
    Returns:
        List of document dictionaries with id, title, content, and category.
    """
    return [
        {
            "id": "policy_001",
            "title": "Home Office Equipment Reimbursement",
            "content": "Employees working from home may claim up to $500 per year for office equipment including desks, chairs, monitors, and computer accessories. Receipts must be submitted within 30 days of purchase. This policy applies to full-time remote workers only. The equipment must be used primarily for work purposes and should be ergonomic and suitable for a professional home office environment.",
            "category": "reimbursement"
        },
        {
            "id": "policy_002", 
            "title": "Travel Expense Guidelines",
            "content": "Business travel expenses are reimbursable when pre-approved by your manager. Meals are covered up to $50 per day, hotel stays up to $200 per night. All receipts must be submitted within 14 days of return. International travel requires additional approval from the department head. Travel insurance is mandatory for all business trips exceeding 7 days.",
            "category": "travel"
        },
        {
            "id": "policy_003",
            "title": "Remote Work Furniture Policy", 
            "content": "Remote employees may purchase ergonomic furniture for their home office setup. This includes standing desks, ergonomic chairs, and monitor arms. Maximum reimbursement is $300 per item with manager approval required. All furniture must meet ergonomic standards and be purchased from approved vendors. Receipts must be submitted within 45 days of purchase.",
            "category": "reimbursement"
        },
        {
            "id": "policy_004",
            "title": "Equipment and Supplies Reimbursement",
            "content": "Work-related equipment and supplies purchased for home office use are eligible for reimbursement. This covers laptops, monitors, keyboards, mice, and other computer peripherals. Submit expense reports with receipts for approval. Equipment must be used for work purposes and should be compatible with company systems. Annual limit is $1000 per employee.",
            "category": "reimbursement"
        },
        {
            "id": "policy_005",
            "title": "Vacation and PTO Policy",
            "content": "Full-time employees accrue 15 days of paid time off per year. Vacation requests must be submitted at least 2 weeks in advance. Unused PTO does not roll over to the next year. Emergency leave can be taken with manager approval. Sick leave is separate from vacation time and does not count against PTO balance.",
            "category": "benefits"
        }
    ]


def chunk_documents(documents: List[Dict], verbose: bool = True) -> List[Dict]:
    """
    Chunk documents into smaller pieces for better retrieval.
    
    Args:
        documents: List of document dictionaries
        verbose: Whether to print progress information
        
    Returns:
        List of chunk dictionaries with id, title, content, category, and source_doc.
    """
    if verbose:
        print(f"📄 Loaded {len(documents)} policy documents")
    
    # Configure text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=CHUNK_SEPARATORS
    )
    
    # Chunk all documents
    all_chunks = []
    for doc in documents:
        chunks = text_splitter.split_text(doc["content"])
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "id": f"{doc['id']}_chunk_{i}",
                "title": doc["title"],
                "content": chunk,
                "category": doc["category"],
                "source_doc": doc["id"]
            })
    
    if verbose:
        avg_size = sum(len(chunk['content']) for chunk in all_chunks) // len(all_chunks) if all_chunks else 0
        print(f"✂️ Created {len(all_chunks)} chunks from {len(documents)} documents")
        print(f"📏 Average chunk size: {avg_size} characters")
    
    return all_chunks


def load_and_chunk_documents(verbose: bool = True) -> List[Dict]:
    """
    Load sample documents and chunk them for better retrieval.
    
    Args:
        verbose: Whether to print progress information
        
    Returns:
        List of chunk dictionaries ready for vector storage.
    """
    if verbose:
        print("📚 SECTION 1: DOCUMENT LOADING & CHUNKING")
        print("=" * 50)
    
    documents = load_sample_documents()
    chunks = chunk_documents(documents, verbose=verbose)
    
    return chunks

