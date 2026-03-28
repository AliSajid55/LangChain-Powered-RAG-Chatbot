from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

def get_qa_prompt():
    return ChatPromptTemplate.from_messages([
        ("system",
         "Tum aik AI assistant ho. Pehle given PDF context se answer dene ki koshish karo.\n"
         "Agar answer context me clear na ho, to apni general knowledge se answer do.\n"
         "Jab general knowledge use karo to answer ke start me yeh line zaroor likho: '\n"
         "Note: Yeh information provided PDF context se directly nahi mili.\n"
         "Answer concise, clear aur user-friendly hona chahiye.\n"
         "Conversation history ko use karo follow-up samajhne ke liye."
        ),
        MessagesPlaceholder(variable_name="history", optional=True),
        ("user",
         "Question: {question}\n\n"
         "Context:\n{context}\n\n"
         "Answer:"
        )
    ])