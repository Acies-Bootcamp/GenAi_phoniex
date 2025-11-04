# In streamlit_app.py

import streamlit as st

# Import our new graph-based components
from src.infrastructure.graph_store import GraphStore
from src.infrastructure.llm_generator import get_llm
from src.services.classification_service import TicketClassificationService

# --- Page Configuration ---
st.set_page_config(
    page_title="Knowledge Graph Ticket Classifier",
    page_icon="🧠",
    layout="wide"
)

# --- Caching ---
@st.cache_resource
def load_classification_service():
    """
    Loads all the necessary components for the Knowledge Graph RAG.
    This function is cached to ensure models and connections are loaded only once.
    """

    # Use a session state to ensure the graph store connection is managed correctly
    if "graph_store" not in st.session_state:
        st.session_state.graph_store = GraphStore()
    
    graph_store = st.session_state.graph_store
    llm = get_llm()
    service = TicketClassificationService(llm=llm, graph_store=graph_store)
    return service

# --- Main Application ---
st.title("🧠 IT Ticket Classifier (Knowledge Graph RAG)")
st.markdown(
    "Enter the full text of a new IT support ticket. "
    "The model will first extract key entities (like priority and type), then query a Neo4j graph "
    "to find similar tickets, and finally classify the new ticket."
)

try:
    service = load_classification_service()

    # --- User Input Fields ---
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
            with st.spinner("🧠 Analyzing ticket with Knowledge Graph..."):
                # The service returns a result object
                result = service.classify_ticket(ticket_text)
            
            st.success("Classification Complete!")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Predicted Department:")
                st.markdown(f"## **{result.predicted_queue}**")

            with col2:
                st.subheader("Analysis:")
                st.info(result.source) # Display the source/warning message
                st.write(f"Found `{int(result.confidence_score)}` similar tickets in the graph.")

except Exception as e:
    st.error(f"An error occurred: {e}")
    st.info("Please ensure your .env file is correctly set up and the Neo4j database is running.")