import os
from dotenv import load_dotenv
from pydantic import SecretStr
from langchain_openai import ChatOpenAI

load_dotenv()

def get_model():
	api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
	if not api_key:
		raise ValueError(
			"OPENROUTER_API_KEY (or OPENAI_API_KEY) is missing. Set it in your .env file."
		)

	return ChatOpenAI(
		model="openai/gpt-4o-mini",
		api_key=SecretStr(api_key),
		base_url="https://openrouter.ai/api/v1",
		temperature=0,
	)
