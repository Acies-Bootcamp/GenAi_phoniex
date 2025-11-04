# In main_evaluate.py

import time
from sklearn.metrics import classification_report
from tqdm import tqdm

# Import our modular components
from src.infrastructure.data_loader import load_and_preprocess_data
# We NO LONGER need the embedding_model or vector_store for this approach
from src.infrastructure.graph_store import GraphStore
from src.infrastructure.llm_generator import get_llm
from src.services.classification_service import TicketClassificationService

DATA_FILE_PATH = "aa_dataset-tickets-multi-lang-5-2-50-version.csv"

def main():
    print("--- Starting Knowledge Graph RAG Evaluation ---")

    # Step 1: Load the evaluation data. This part remains the same.
    _, evaluation_docs = load_and_preprocess_data(DATA_FILE_PATH)
    
    # Let's limit the evaluation to a smaller sample first to ensure it works.
    # You can remove this line to run the full evaluation later.
    evaluation_docs = evaluation_docs[:100]
    print(f"--- Limiting evaluation to the first {len(evaluation_docs)} documents ---")

    if not evaluation_docs:
        print("No evaluation documents were loaded. Exiting.")
        return

    # Step 2: Initialize the components for the KG service.
    # This is the main change: we initialize the GraphStore.
    graph_store = GraphStore()
    llm = get_llm()
    
    # Step 3: Initialize the classification service.
    # We now pass the 'graph_store' to the service.
    service = TicketClassificationService(llm=llm, graph_store=graph_store)

    # Step 4: Run predictions and collect results.
    print(f"Running predictions on {len(evaluation_docs)} evaluation documents...")
    
    true_labels = []
    predicted_labels = []

    for doc in tqdm(evaluation_docs, desc="Evaluating KG RAG"):
        true_queue = doc.metadata.get('queue')
        ticket_text = doc.page_content
        
        try:
            # The service now returns a result object. We get the prediction from it.
            result_obj = service.classify_ticket(ticket_text)
            predicted_queue = result_obj.predicted_queue
            
            true_labels.append(true_queue)
            predicted_labels.append(predicted_queue)

        except Exception as e:
            print(f"\nError processing a ticket: {e}")
            predicted_labels.append("CLASSIFICATION_FAILED")
            true_labels.append(true_queue)

        # Add a small delay to be kind to the API, especially for the entity extraction step.
        time.sleep(1)

    # Step 5: Generate and print the classification report.
    print("\n--- Evaluation Results (Knowledge Graph RAG) ---")
    report = classification_report(true_labels, predicted_labels, zero_division=0)
    print(report)
    
    # Don't forget to close the graph store connection
    graph_store.close()
    
    print("--- Evaluation Complete ---")

if __name__ == "__main__":
    main()