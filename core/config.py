import yaml
from pathlib import Path
from typing import Optional, Literal
from pydantic import BaseModel, Field

class LLMSettings(BaseModel):
    provider: Literal["openai", "google", "anthropic"]
    model_name: str
    temperature: float = 0.7

class EmbeddingSettings(BaseModel):
    provider: Literal["openai", "google", "huggingface"]
    model_name: str

class VectorStoreSettings(BaseModel):
    type: Literal["faiss", "chroma"]
    metric: Literal["cosine", "l2", "ip"]

class RetrievalSettings(BaseModel):
    type: Literal["standard", "mmr", "multi_query"]
    top_k: int = 4
    fetch_k: int = 20
    lambda_mult: float = 0.5  # for MMR

class RAGConfig(BaseModel):
    llm: LLMSettings
    embeddings: EmbeddingSettings
    vector_store: VectorStoreSettings
    retrieval: RetrievalSettings

def load_config(config_path: str = "config/settings.yaml") -> RAGConfig:
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)
    return RAGConfig(**config_dict)
