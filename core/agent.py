from operator import itemgetter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from core.config import RAGConfig
from core.factories import LLMFactory, EmbeddingsFactory, VectorStoreFactory, RetrieverFactory

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

class RAGAgent:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.llm = LLMFactory.get_llm(config)
        self.embeddings = EmbeddingsFactory.get_embeddings(config)
        self.vectorstore = None
        self.retriever = None
        self.chain = None

    def ingest_documents(self, documents: list):
        self.vectorstore = VectorStoreFactory.get_vector_store(self.config, self.embeddings, documents)
        self.retriever = RetrieverFactory.get_retriever(self.config, self.vectorstore, self.llm)
        self.build_chain()

    def build_chain(self):
        prompt = ChatPromptTemplate.from_template(
            """Answer the question based only on the following context:
            {context}
            
            Question: {question}
            """
        )

        self.chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def query(self, question: str):
        if not self.chain:
            raise ValueError("RAG chain not initialized. Call ingest_documents first.")
        return self.chain.invoke(question)
