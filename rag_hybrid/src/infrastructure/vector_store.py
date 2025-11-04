import os
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from typing import List

# Define the path where the FAISS index will be stored.
# We place it inside the knowledge_base directory.
FAISS_INDEX_PATH = "knowledge_base/faiss_index"

def build_and_save_vector_store(documents: List[Document], embedding_model: Embeddings) -> None:
    """
    Builds a FAISS vector store from a list of documents and saves it to disk.

    Args:
        documents: A list of LangChain Document objects.
        embedding_model: The embedding model to use for vectorizing the documents.
    """
    # Check if the index already exists. If so, we might not want to rebuild it.
    # For this project, we'll just print a message, but in a real app, you might exit.
    if os.path.exists(FAISS_INDEX_PATH):
        print(f"Index already exists at {FAISS_INDEX_PATH}. Skipping build.")
        # If you want to force a rebuild, you would first remove the old directory.
        # import shutil
        # shutil.rmtree(FAISS_INDEX_PATH)
        return

    print(f"Building FAISS index from {len(documents)} documents...")
    # This is the core step: FAISS.from_documents() takes the texts,
    # uses the embedding_model to convert them to vectors, and builds the index.
    vector_store = FAISS.from_documents(documents, embedding_model)

    print(f"Saving FAISS index to {FAISS_INDEX_PATH}...")
    # Save the index to the specified path.
    vector_store.save_local(FAISS_INDEX_PATH)
    print("Index saved successfully.")


def load_vector_store(embedding_model: Embeddings) -> FAISS:
    """
    Loads a pre-built FAISS vector store from disk.

    Args:
        embedding_model: The same embedding model used to create the index.

    Returns:
        The loaded FAISS vector store instance.
    """
    # Check if the index path exists.
    if not os.path.exists(FAISS_INDEX_PATH):
        raise FileNotFoundError(f"FAISS index not found at {FAISS_INDEX_PATH}. "
                              "Please run the main_build_index.py script first.")

    print(f"Loading FAISS index from {FAISS_INDEX_PATH}...")
    # We need to provide the embedding model again to correctly load the index.
    # The allow_dangerous_deserialization flag is required for loading from local storage.
    vector_store = FAISS.load_local(
        FAISS_INDEX_PATH,
        embedding_model,
        allow_dangerous_deserialization=True 
    )
    print("Index loaded successfully.")
    return vector_store