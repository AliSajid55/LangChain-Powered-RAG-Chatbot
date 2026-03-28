import os
import hashlib
from pinecone import Pinecone, ServerlessSpec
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


def _make_chunk_id(doc):
    source = str(doc.metadata.get("source", ""))
    page = str(doc.metadata.get("page", ""))
    text = doc.page_content or ""
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return f"{source}:{page}:{digest}"


def _extract_existing_ids(fetch_response):
    # Pinecone SDK versions can expose vectors as either an attribute or dict key.
    vectors = getattr(fetch_response, "vectors", None)
    if vectors is None and isinstance(fetch_response, dict):
        vectors = fetch_response.get("vectors", {})
    if vectors is None:
        return set()
    return set(vectors.keys())


def _is_already_indexed(index, chunk_ids, sample_size=12):
    if not chunk_ids:
        return True

    sample_ids = chunk_ids[:sample_size]
    fetch_response = index.fetch(ids=sample_ids)
    existing_ids = _extract_existing_ids(fetch_response)
    return all(doc_id in existing_ids for doc_id in sample_ids)

def create_index(chunks):
    client = _get_pinecone_client()
    api_key = os.getenv("PINECONE_API_KEY")

    index_name = "rag-chatbot"

    if not client.has_index(index_name):
        client.create_index(
            name=index_name,
            dimension=1536,
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )

    embeddings = get_embeddings()

    vectorstore = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
        pinecone_api_key=api_key,
        text_key="text",
    )

    index = client.Index(index_name)
    chunk_ids = [_make_chunk_id(doc) for doc in chunks]

    if _is_already_indexed(index, chunk_ids):
        print("All chunks already exist in Pinecone. Skipping indexing.")
    else:
        vectorstore.add_documents(chunks, ids=chunk_ids)
        print(f"Indexed {len(chunks)} chunks.")

    return vectorstore