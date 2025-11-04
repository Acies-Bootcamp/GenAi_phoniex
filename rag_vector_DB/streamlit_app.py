# In streamlit_app.py

import streamlit as st
from src.infrastructure.embedding_model import get_embedding_model
from src.infrastructure.vector_store import load_vector_store
from src.infrastructure.llm_generator import get_llm
from src.services.classification_service import TicketClassificationService

# --- Page Configuration ---
st.set_page_config(page_title="IT Ticket Classifier", page_icon="🤖", layout="wide")

# --- Caching ---
@st.cache_resource
def load_classification_service():
    print("--- Initializing application components (this will run only once) ---")
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)
    llm = get_llm()
    retriever = vector_store.as_retriever()
    service = TicketClassificationService(llm=llm, retriever=retriever)
    print("--- Initialization complete ---")
    return service

# --- Main Application ---
st.title("🤖 IT Ticket Classification Assistant")
st.markdown(
    "Enter the full text of a new IT support ticket below. The RAG model will analyze it and predict the most appropriate department."
)

try:
    service = load_classification_service()

    # --- User Input Fields (Combined into one) ---
    with st.form("ticket_form"):
        ticket_text = st.text_area(
            "Enter full ticket text (including subject and body)", 
            height=250, 
            placeholder="Subject: Cannot connect to office Wi-Fi\n\nMy work laptop is unable to see or connect to the 'CorpNet_Secure' Wi-Fi network at my desk..."
        )
        
        submitted = st.form_submit_button("Classify Ticket")

    # --- Classification Logic ---
    if submitted:
        if not ticket_text.strip():
            st.error("Please enter the ticket text.")
        else:
            with st.spinner("🧠 Analyzing ticket and retrieving context..."):
                # The service now returns a result object
                result = service.classify_ticket(ticket_text)
            
            st.success("Classification Complete!")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Predicted Department:")
                st.markdown(f"## **{result.predicted_queue}**")

            with col2:
                st.subheader("Analysis:")
                st.info(result.source) # Display the source/warning message
                st.write(f"Confidence Score (L2 Distance): `{result.confidence_score:.4f}` (Lower is better)")


except Exception as e:
    st.error(f"An error occurred: {e}")
    st.info("Please ensure your .env file with the GROQ_API_KEY is correctly set up.")