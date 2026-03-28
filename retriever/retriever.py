import os
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
from models.embeddings import get_embeddings

load_dotenv()


def _get_pinecone_client():
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key or api_key == "YOUR_KEY":
        raise ValueError(
            "PINECONE_API_KEY is missing or invalid. Set it in your .env file before running app.py."
        )
    return Pinecone(api_key=api_key)

def get_retriever():
    _get_pinecone_client()
    api_key = os.getenv("PINECONE_API_KEY")

    vectorstore = PineconeVectorStore(
        index_name="rag-chatbot",
        embedding=get_embeddings(),
        pinecone_api_key=api_key,
        text_key="text",
    )

    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 20, "lambda_mult": 0.5},
    )