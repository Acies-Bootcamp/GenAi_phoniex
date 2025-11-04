# In main_evaluate.py

import time
from sklearn.metrics import classification_report
from tqdm import tqdm

# Import all the infrastructure components we now need
from src.infrastructure.data_loader import load_and_preprocess_data
from src.infrastructure.embedding_model import get_embedding_model
from src.infrastructure.vector_store import load_vector_store
from src.infrastructure.graph_store import GraphStore 
from src.infrastructure.llm_generator import get_llm
from src.services.classification_service import TicketClassificationService

DATA_FILE_PATH = "aa_dataset-tickets-multi-lang-5-2-50-version.csv"

def main():
    """
    Main function to evaluate the Hybrid RAG model's performance.
    """
    print("--- Starting Hybrid RAG Evaluation ---")

    # Step 1: Load the evaluation data.
    _, evaluation_docs = load_and_preprocess_data(DATA_FILE_PATH)
    
    # Limit the evaluation for a quick test run. Remove to run on the full set.
    evaluation_docs = evaluation_docs[:100]
    print(f"--- Limiting evaluation to the first {len(evaluation_docs)} documents ---")

    if not evaluation_docs:
        print("No evaluation documents were loaded. Exiting.")
        return

    # Step 2: Initialize ALL the necessary components for the hybrid service.
    print("Initializing components for Hybrid RAG...")
    # For Semantic Search
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)
    vector_retriever = vector_store.as_retriever()
    
    # For Structured Search
    graph_store = GraphStore()
    
    # The LLM
    llm = get_llm()
    
    # Step 3: Initialize the Hybrid classification service.
    # We inject all three dependencies.
    service = TicketClassificationService(
        llm=llm, 
        vector_retriever=vector_retriever, 
        graph_store=graph_store
    )

    # Step 4: Run predictions and collect results.
    print(f"Running predictions on {len(evaluation_docs)} evaluation documents...")
    
    true_labels = []
    predicted_labels = []

    for doc in tqdm(evaluation_docs, desc="Evaluating Hybrid RAG"):
        true_queue = doc.metadata.get('queue')
        ticket_text = doc.page_content
        
        try:
            result_obj = service.classify_ticket(ticket_text)
            predicted_queue = result_obj.predicted_queue
            
            true_labels.append(true_queue)
            predicted_labels.append(predicted_queue)

        except Exception as e:
            print(f"\nError processing a ticket: {e}")
            predicted_labels.append("CLASSIFICATION_FAILED")
            true_labels.append(true_queue)

        time.sleep(1) # Be kind to the API

    # Step 5: Generate and print the classification report.
    print("\n--- Evaluation Results (Hybrid RAG) ---")
    report = classification_report(true_labels, predicted_labels, zero_division=0)
    print(report)
    
    # Close the graph store connection
    graph_store.close()
    
    print("--- Evaluation Complete ---")

if __name__ == "__main__":
    main()