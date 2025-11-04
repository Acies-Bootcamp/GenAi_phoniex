from src.infrastructure.data_loader import load_and_preprocess_data
from src.infrastructure.embedding_model import get_embedding_model
from src.infrastructure.vector_store import build_and_save_vector_store

# Define the path to your dataset
DATA_FILE_PATH = "aa_dataset-tickets-multi-lang-5-2-50-version.csv"

def main():
    """
    Main function to build and save the vector store.
    """
    print("--- Starting Knowledge Base Creation ---")

    # Step 1: Load and preprocess the data from the CSV file.
    # We only need the 'knowledge_base_docs' for building the index.
    # The 'evaluation_docs' will be used later for testing.
    knowledge_base_docs, _ = load_and_preprocess_data(DATA_FILE_PATH)
    
    if not knowledge_base_docs:
        print("No documents were loaded. Exiting.")
        return

    # Step 2: Initialize the embedding model.
    embedding_model = get_embedding_model()

    # Step 3: Build the FAISS vector store from the documents and save it to disk.
    build_and_save_vector_store(knowledge_base_docs, embedding_model)

    print("--- Knowledge Base Creation Complete ---")

if __name__ == "__main__":
    # This block ensures the main() function is called only when the script is executed directly
    main()