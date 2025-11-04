# In streamlit_app.py

import streamlit as st

# Import all the necessary components for the hybrid model
from src.infrastructure.embedding_model import get_embedding_model
from src.infrastructure.vector_store import load_vector_store
from src.infrastructure.graph_store import GraphStore
from src.infrastructure.llm_generator import get_llm
from src.services.classification_service import TicketClassificationService

# --- Page Configuration ---
st.set_page_config(
    page_title="Hybrid RAG Ticket Classifier",
    page_icon="🚀",
    layout="wide"
)

# --- Caching ---
# This single cached function will initialize all our components
@st.cache_resource
def load_classification_service():
    """
    Loads all components for the Hybrid RAG and initializes the service.
    This is cached to ensure models and connections are loaded only once.
    """
    print("--- Initializing application components (this will run only once) ---")
    
    # Initialize VectorDB components
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)
    vector_retriever = vector_store.as_retriever()
    
    # Initialize Knowledge Graph components
    # Use session state to manage the Neo4j connection correctly across reruns
    if "graph_store" not in st.session_state:
        st.session_state.graph_store = GraphStore()
    graph_store = st.session_state.graph_store
    
    # Initialize the LLM
    llm = get_llm()
    
    # Initialize the Hybrid Service with all its dependencies
    service = TicketClassificationService(
        llm=llm, 
        vector_retriever=vector_retriever, 
        graph_store=graph_store
    )
    print("--- Initialization complete ---")
    return service

# --- Main Application ---
st.title("🚀 IT Ticket Classifier (Hybrid RAG)")
st.markdown(
    "This advanced RAG model combines **semantic search** (Vector DB) and **structured search** (Knowledge Graph) "
    "to provide the most accurate ticket classification."
)

try:
    service = load_classification_service()

    # --- User Input ---
    with st.form("ticket_form"):
        ticket_text = st.text_area(
            "Enter full ticket text", 
            height=250, 
            placeholder="Subject: Critical login failure on the billing portal...\n\nI am unable to access my account. Every time I try to log in, it says 'Authentication Error'. This is an urgent problem."
        )
        submitted = st.form_submit_button("Classify Ticket")

    # --- Classification Logic ---
    if submitted:
        if not ticket_text.strip():
            st.error("Please enter the ticket text.")
        else:
            with st.spinner("🚀 Running Hybrid Search & Analysis..."):
                result = service.classify_ticket(ticket_text)
            
            st.success("Classification Complete!")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Predicted Department:")
                st.markdown(f"## **{result.predicted_queue}**")

            with col2:
                st.subheader("Analysis:")
                st.info(result.source)
                st.write(f"Found and re-ranked `{int(result.confidence_score)}` relevant documents to form the context.")

except Exception as e:
    st.error(f"An error occurred: {e}")
    st.info("Please ensure your .env file is correctly set up, the FAISS index exists, and the Neo4j database is running.")