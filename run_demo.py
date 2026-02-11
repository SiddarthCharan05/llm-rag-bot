#!/usr/bin/env python3
"""
Simple entry point script for running the RAG demo.
Can be run directly: python run_demo.py
"""

from src.main import initialize_rag_system, process_query


def main():
    """Main execution function."""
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


if __name__ == "__main__":
    main()

