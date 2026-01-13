import os
from typing import List, Dict, Any
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import HuggingFaceHub
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

class CrediTrustRAG:
    def __init__(self, vector_db_path: str = "./vector_store/"):
        """
        Initializes the RAG pipeline using the pre-built vector store.
        """
        # 1. Initialize Embedding Model (Must match Task 2: all-MiniLM-L6-v2)
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # 2. Load the Persisted Vector Store (ChromaDB)
        if not os.path.exists(vector_db_path):
            raise FileNotFoundError(f"Vector store not found at {vector_db_path}")
            
        self.vector_db = Chroma(
            persist_directory=vector_db_path, 
            embedding_function=self.embeddings
        )
        
        # 3. Define the Prompt Template (Task 3 Requirement)
        self.template = """
        You are a financial analyst assistant for CrediTrust Financial. 
        Your goal is to provide a concise, evidence-backed answer to the user's question 
        based ONLY on the provided customer complaint excerpts.

        Context:
        {context}

        Question: {question}

        Strict Instructions:
        - Use only the information in the context.
        - If the answer isn't there, say "I don't have enough information from the complaints to answer this."
        - Be professional and highlight key trends if applicable.

        Answer:"""
        
        self.PROMPT = PromptTemplate(
            template=self.template, 
            input_variables=["context", "question"]
        )

        # 4. Setup the LLM (Using Mistral-7B as a high-performing open-source choice)
        # Note: Requires HF_TOKEN in environment variables
        self.llm = HuggingFaceHub(
            repo_id="mistralai/Mistral-7B-Instruct-v0.2",
            model_kwargs={"temperature": 0.1, "max_new_tokens": 512}
        )

    def get_response(self, query: str) -> Dict[str, Any]:
        """
        Executes the RAG chain and returns the answer plus source documents.
        """
        # Task 3 Requirement: Top-k similarity search (k=5)
        retriever = self.vector_db.as_retriever(search_kwargs={"k": 5})
        
        chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": self.PROMPT},
            return_source_documents=True
        )
        
        return chain.invoke({"query": query})

# Example usage for testing (Task 3 Qualitative Evaluation)
if __name__ == "__main__":
    rag_system = CrediTrustRAG()
    test_query = "What are the most common issues reported for Credit Cards?"
    result = rag_system.get_response(test_query)
    
    print(f"\nAI Response:\n{result['result']}")
    print("\nSources Used:")
    for doc in result['source_documents']:
        print(f"- Complaint ID: {doc.metadata.get('complaint_id', 'N/A')}")