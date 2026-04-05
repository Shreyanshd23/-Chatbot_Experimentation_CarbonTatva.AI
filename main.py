from core.config import load_config
from core.agent import RAGAgent
from langchain.docstore.document import Document
import os

def load_sample_docs():
    # Example data for testing
    texts = [
        "The LangChain framework allows for building modular AI applications.",
        "RAG (Retrieval-Augmented Generation) combines LLMs with external knowledge stores.",
        "FAISS is an efficient library for dense vector similarity search.",
        "MMR (Maximum Marginal Relevance) helps to reduce redundancy in retrieved documents.",
        "Google Gemini and OpenAI GPT-4 are powerful large language models."
    ]
    return [Document(page_content=t) for t in texts]

def main():
    # Load configuration
    config = load_config()
    print(f"--- Configuration Loaded ---")
    print(f"LLM: {config.llm.provider} ({config.llm.model_name})")
    print(f"Embeddings: {config.embeddings.provider}")
    print(f"Vector Store: {config.vector_store.type}")
    print(f"Retrieval: {config.retrieval.type}")
    
    # Initialize Agent
    agent = RAGAgent(config)
    
    # Load and ingest documents
    docs = load_sample_docs()
    print(f"\nIngesting {len(docs)} documents...")
    agent.ingest_documents(docs)
    
    # Run a test query
    question = "What is the benefit of MMR in retrieval?"
    print(f"\nQuestion: {question}")
    
    try:
        response = agent.query(question)
        print(f"\nResponse: {response}")
    except Exception as e:
        print(f"\nError: {e}")
        print("Note: Ensure your API keys are set in the .env file.")

if __name__ == "__main__":
    main()
