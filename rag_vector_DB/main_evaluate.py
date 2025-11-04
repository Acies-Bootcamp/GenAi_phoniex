# In main_evaluate.py

from sklearn.metrics import classification_report
from tqdm import tqdm # A library to show a smart progress bar

# Import our modular components
from src.infrastructure.data_loader import load_and_preprocess_data
from src.infrastructure.embedding_model import get_embedding_model
from src.infrastructure.vector_store import load_vector_store
from src.infrastructure.llm_generator import get_llm
from src.services.classification_service import TicketClassificationService

# Define the path to your dataset
DATA_FILE_PATH = "aa_dataset-tickets-multi-lang-5-2-50-version.csv"

def main():
    """
    Main function to evaluate the RAG model's performance.
    """
    print("--- Starting Evaluation ---")

    # Step 1: Load the evaluation data.
    # We only need the 'evaluation_docs' for this script.
    _, evaluation_docs = load_and_preprocess_data(DATA_FILE_PATH)
    evaluation_docs = evaluation_docs[:100]
    if not evaluation_docs:
        print("No evaluation documents were loaded. Exiting.")
        return

    # Step 2: Initialize all the necessary components for the service.
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)
    llm = get_llm()
    
    # The retriever is created from our loaded vector store
    retriever = vector_store.as_retriever()

    # Step 3: Initialize the classification service.
    # This is where we inject the dependencies (llm and retriever).
    service = TicketClassificationService(llm=llm, retriever=retriever)

    # Step 4: Run predictions and collect results.
    print(f"Running predictions on {len(evaluation_docs)} evaluation documents...")
    
    # We will store the true labels and our model's predicted labels here
    true_labels = []
    predicted_labels = []

    # Use tqdm for a nice progress bar during the loop
    for doc in tqdm(evaluation_docs, desc="Evaluating"):
        # The true label is in the document's metadata
        true_queue = doc.metadata.get('queue')
        
        # The text to classify is the document's page_content
        ticket_text = doc.page_content
        
        # Get the prediction from our service
        predicted_queue = service.classify_ticket(ticket_text)
        
        true_labels.append(true_queue)
        predicted_labels.append(predicted_queue)

    # Step 5: Generate and print the classification report.
    print("\n--- Evaluation Results ---")
    
    # This function from scikit-learn does all the hard work of calculating metrics
    report = classification_report(true_labels, predicted_labels, zero_division=0)
    
    print(report)
    print("--- Evaluation Complete ---")


if __name__ == "__main__":
    main()