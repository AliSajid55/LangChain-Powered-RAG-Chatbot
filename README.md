# RAG Q&A Chatbot

A production-oriented Retrieval-Augmented Generation (RAG) chatbot built with LangChain, Pinecone, and OpenRouter/OpenAI-compatible APIs. The application ingests PDF content, stores vector embeddings in Pinecone, retrieves relevant context with MMR search, and generates grounded answers with source attribution.

## Key Features

- End-to-end RAG pipeline: document loading, chunking, indexing, retrieval, and response generation.
- Source-aware answers with document and page references.
- Session-based chat memory for follow-up questions.
- Idempotent indexing behavior to avoid duplicate vector uploads.
- Supports OpenRouter/OpenAI-style chat and embedding endpoints.

## Project Structure

```text
Rag_Q&A_Chatbot/
|- app.py                    # CLI chatbot entry point
|- .env.example              # Environment variable template
|- requirements.txt          # Python dependencies
|- ingestion/
|  |- loader.py              # PDF loading
|  |- splitter.py            # Chunking logic
|  |- indexer.py             # Pinecone indexing
|- retriever/
|  |- retriever.py           # Retriever configuration
|- chains/
|  |- rag_chain.py           # RAG orchestration chain
|- models/
|  |- llm.py                 # Chat model setup
|  |- embeddings.py          # Embedding model setup
|- prompts/
|  |- qa_prompt.py           # QA prompt template
|- memory/
|  |- memory.py              # Session memory store
|- data/                     # Input documents
```

## Architecture Overview

1. Load PDF documents from the `data/` directory.
2. Split content into overlapping chunks.
3. Create/update Pinecone index (`rag-chatbot`) and store embeddings.
4. Retrieve top-k relevant chunks using MMR search.
5. Build prompt with retrieved context + conversation history.
6. Generate answer and return sources with page details.

## Prerequisites

- Python 3.10+
- Pinecone account and API key
- OpenRouter or OpenAI-compatible API key

## Setup

1. Clone repository and move into project folder.
2. Create a virtual environment.
3. Install dependencies.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

4. Create your environment file:

```bash
copy .env.example .env
```

5. Update `.env` with valid keys:

```env
# Use either OPENROUTER_API_KEY or OPENAI_API_KEY
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENAI_API_KEY=your_openai_api_key_here

PINECONE_API_KEY=your_pinecone_api_key_here
```

## Run the Chatbot

```bash
python app.py
```

At startup, the app will:

- Load and split `data/Final Email Document.pdf`
- Create/check Pinecone index
- Index chunks (if not already present)
- Start interactive Q&A loop

Type `exit` or `quit` to stop the session.

## Configuration Notes

- Pinecone index name is currently fixed as `rag-chatbot`.
- Embeddings model: `text-embedding-3-small`.
- Chat model: `openai/gpt-4o-mini` via OpenRouter-compatible base URL.
- Retriever strategy: MMR (`k=4`, `fetch_k=20`, `lambda_mult=0.5`).

## Security and Secrets

- Never commit `.env`.
- Keep API keys in local environment variables only.
- `.env.example` is safe to commit and intended for onboarding.
- `.gitignore` is configured to block common secret and local runtime files.

## Troubleshooting

- Missing API key errors:
	Ensure `.env` exists and required keys are set correctly.
- Pinecone indexing/retrieval issues:
	Verify account access, region availability, and key permissions.
- Empty or weak answers:
	Confirm source PDF exists in `data/` and indexing completed successfully.

## Roadmap Suggestions

- Add automated evaluation in `evaluation/eval.py`.
- Expose configurable index/model parameters via `config.py`.
- Add unit tests for ingestion, retrieval, and chain behavior.
- Add Docker support for reproducible deployment.

## License

No license file is currently defined. Add a `LICENSE` file before public distribution.
