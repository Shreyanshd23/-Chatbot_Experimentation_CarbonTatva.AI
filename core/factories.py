import os
from typing import Optional, Any
from dotenv import load_dotenv

# LangChain Imports
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS, Chroma
from langchain.retrievers import MultiQueryRetriever
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

from core.config import RAGConfig

load_dotenv()

class LLMFactory:
    @staticmethod
    def get_llm(config: RAGConfig) -> Any:
        provider = config.llm.provider
        if provider == "openai":
            return ChatOpenAI(model=config.llm.model_name, temperature=config.llm.temperature)
        elif provider == "google":
            return ChatGoogleGenerativeAI(model=config.llm.model_name, temperature=config.llm.temperature)
        elif provider == "anthropic":
            # Assuming langchain-anthropic is installed
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=config.llm.model_name, temperature=config.llm.temperature)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

class EmbeddingsFactory:
    @staticmethod
    def get_embeddings(config: RAGConfig) -> Any:
        provider = config.embeddings.provider
        if provider == "openai":
            return OpenAIEmbeddings(model=config.embeddings.model_name)
        elif provider == "google":
            return GoogleGenerativeAIEmbeddings(model=config.embeddings.model_name)
        elif provider == "huggingface":
            return HuggingFaceEmbeddings(model_name=config.embeddings.model_name)
        else:
            raise ValueError(f"Unsupported Embedding provider: {provider}")

class VectorStoreFactory:
    @staticmethod
    def get_vector_store(config: RAGConfig, embeddings: Any, documents: Optional[list] = None) -> Any:
        vs_type = config.vector_store.type
        distance_strategy = config.vector_store.metric
        
        # Map metric names to LangChain/FAISS specific names if needed
        # FAISS uses 'METRIC_INNER_PRODUCT', 'METRIC_L2', etc.
        # Most LC wrappers handle this via the 'distance_strategy' param.
        
        if vs_type == "faiss":
            if documents:
                return FAISS.from_documents(documents, embeddings)
            return FAISS(embeddings, None, None, None) # Placeholder for empty
        elif vs_type == "chroma":
            if documents:
                return Chroma.from_documents(documents, embeddings)
            return Chroma(embedding_function=embeddings)
        else:
            raise ValueError(f"Unsupported Vector Store: {vs_type}")

class RetrieverFactory:
    @staticmethod
    def get_retriever(config: RAGConfig, vectorstore: Any, llm: Optional[Any] = None) -> Any:
        retrieval_type = config.retrieval.type
        search_kwargs = {
            "k": config.retrieval.top_k,
            "fetch_k": config.retrieval.fetch_k,
            "lambda_mult": config.retrieval.lambda_mult
        }
        
        if retrieval_type == "standard":
            return vectorstore.as_retriever(search_kwargs={"k": config.retrieval.top_k})
        elif retrieval_type == "mmr":
            return vectorstore.as_retriever(
                search_type="mmr", 
                search_kwargs=search_kwargs
            )
        elif retrieval_type == "multi_query":
            if not llm:
                raise ValueError("LLM must be provided for MultiQueryRetriever")
            return MultiQueryRetriever.from_llm(
                retriever=vectorstore.as_retriever(), 
                llm=llm
            )
        else:
            raise ValueError(f"Unsupported Retrieval type: {retrieval_type}")
