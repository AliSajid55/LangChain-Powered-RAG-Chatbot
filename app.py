from ingestion.loader import load_documents
from ingestion.splitter import split_docs
from ingestion.indexer import create_index
from retriever.retriever import get_retriever
from chains.rag_chain import get_rag_chain_with_sources
from memory.memory import get_session_history
from langchain_core.runnables.history import RunnableWithMessageHistory

def print_response(response):
	print("\nAnswer:\n")
	print(response["answer"])

	print("\nSources:\n")
	for i, src in enumerate(response["sources"], start=1):
		source = src.get("source", "unknown")
		page = src.get("page_label") or src.get("page") or "?"
		print(f"{i}. {source} (page: {page})")

# Load
docs = load_documents("data/Final Email Document.pdf")

# Split
chunks = split_docs(docs)

# Store
create_index(chunks)

# Retrieve
retriever = get_retriever()

chain = get_rag_chain_with_sources(retriever)
chat_chain = RunnableWithMessageHistory(
	chain,
	get_session_history,
	input_messages_key="question",
	history_messages_key="history",
	output_messages_key="answer",
)

session_id = input("Session ID (default: user-1): ").strip() or "user-1"
print(f"Using session: {session_id}")

print("\nRAG chatbot ready. Type your question and press Enter.")
print("Type 'exit' or 'quit' to stop.\n")

while True:
	question = input("Question: ").strip()

	if not question:
		print("Please enter a question.")
		continue

	if question.lower() in {"exit", "quit"}:
		print("Goodbye!")
		break

	response = chat_chain.invoke(
		{"question": question},
		config={"configurable": {"session_id": session_id}},
	)
	print_response(response)