# In main_build_graph.py

from src.infrastructure.data_loader import load_and_preprocess_data
from src.infrastructure.graph_store import GraphStore

DATA_FILE_PATH = "aa_dataset-tickets-multi-lang-5-2-50-version.csv"

def main():
    """
    Main function to build the knowledge graph.
    """
    print("--- Starting Knowledge Graph Creation ---")
    
    # Initialize the connection to the graph database
    graph_store = GraphStore()
    
    # 1. Clear any old data to ensure a fresh start
    graph_store.clear_database()
    
    # 2. Set up unique constraints for our node labels
    graph_store.setup_constraints()
    
    # 3. Load the data from the CSV file
    # We only need the 'knowledge_base_docs' for building the graph
    knowledge_base_docs, _ = load_and_preprocess_data(DATA_FILE_PATH)
    
    if not knowledge_base_docs:
        print("No documents were loaded. Exiting.")
        graph_store.close()
        return
        
    # 4. Import the processed documents into the graph
    graph_store.import_tickets(knowledge_base_docs)
    
    # 5. Close the database connection
    graph_store.close()
    
    print("--- Knowledge Graph Creation Complete ---")
    print("\nTo view your graph, open Neo4j Desktop, select your database, and click 'Explore'.")

if __name__ == "__main__":
    main()