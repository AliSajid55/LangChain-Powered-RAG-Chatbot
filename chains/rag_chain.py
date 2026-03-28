from typing import Any, cast
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnablePassthrough
from models.llm import get_model
from prompts.qa_prompt import get_qa_prompt

def get_rag_chain_with_sources(retriever: Runnable[Any, Any]) -> Runnable[Any, dict[str, Any]]:

    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    def get_sources(docs):
        unique_sources = []
        seen = set()
        for doc in docs:
            source = str(doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page")
            page_label = doc.metadata.get("page_label")
            key = (source, page, page_label)
            if key in seen:
                continue
            seen.add(key)
            unique_sources.append(
                {
                    "source": source,
                    "page": page,
                    "page_label": page_label,
                }
            )
        return unique_sources

    chain = (
        RunnablePassthrough()
        | {
            "question": lambda x: x["question"] if isinstance(x, dict) else x,
            "history": lambda x: x.get("history", []) if isinstance(x, dict) else [],
        }
        | {
            "docs": lambda x: retriever.invoke(x["question"]),
            "question": lambda x: x["question"],
            "history": lambda x: x["history"],
        }
        | {
            "context": lambda x: format_docs(x["docs"]),
            "question": lambda x: x["question"],
            "history": lambda x: x["history"],
            "sources": lambda x: get_sources(x["docs"]),
        }
        | {
            "answer": get_qa_prompt() | get_model() | StrOutputParser(),
            "sources": lambda x: x["sources"]
        }
    )

    return cast(Runnable[Any, dict[str, Any]], chain)
