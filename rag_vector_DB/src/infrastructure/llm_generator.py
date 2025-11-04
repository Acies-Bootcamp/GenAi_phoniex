# In src/infrastructure/llm_generator.py

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.language_models.chat_models import BaseChatModel

def get_llm() -> BaseChatModel:
    """
    Initializes and returns the Groq Large Language Model.

    This function loads the API key from the .env file and configures the
    ChatGroq model.

    Returns:
        An instance of the ChatGroq model compliant with LangChain's BaseChatModel interface.
    """
    # Load environment variables from the .env file in the project root
    load_dotenv()

    # Get the API key from the environment variables
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found in .env file.")

    print("Initializing Groq LLM...")

    # Initialize the ChatGroq model
    # We use a temperature of 0 to make the model's output more deterministic and factual,
    # which is ideal for a classification task.
    # We can specify a model name, for example "llama3-8b-8192".
    llm = ChatGroq(
        temperature=0,
        model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
        api_key=groq_api_key,
        max_tokens=15
    )

    print("Groq LLM initialized successfully.")
    return llm