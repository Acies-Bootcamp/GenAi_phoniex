# In src/services/classification_service.py

from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from src.domain.ticket import ClassificationResult

CONFIDENCE_THRESHOLD = 0.65

POSSIBLE_QUEUES = [
    "Technical Support", "Customer Service", "Billing and Payments",
    "Product Support", "IT Support", "Returns and Exchanges",
    "Sales and Pre-Sales", "Human Resources", "Service Outages and Maintenance",
    "General Inquiry"
]

class TicketClassificationService:
    def __init__(self, llm: BaseChatModel, retriever: BaseRetriever):
        """
        Initializes the service with a language model and a retriever.
        This is called "Dependency Injection" and makes our service modular.

        Args:
            llm: An instance of a LangChain chat model (like ChatGroq).
            retriever: An instance of a LangChain retriever (like a FAISS retriever).
        """
        self.llm = llm
        self.retriever = retriever
        self.rag_chain = self._build_chain()

    def _format_docs(self, docs):
        """
        Helper function to format the retrieved documents into a single string.
        """
        return "\n\n---\n\n".join([f"Ticket Example:\n{d.page_content}" for d in docs])

    # In src/services/classification_service.py

    def _build_chain(self) -> Runnable:
        
        template = """
        You are an expert ticket classification system. Your only task is to categorize a new ticket into exactly one of the following departments.

        Possible Departments:
        Technical Support, Customer Service, Billing and Payments, Product Support, IT Support, Returns and Exchanges, Sales and Pre-Sales, Human Resources, Service Outages and Maintenance, General Inquiry.

        Analyze the following examples of correctly categorized tickets:
        {context}

        Now, classify the following new ticket.

        New Ticket:
        {question}

        Instructions:
        1. Read the new ticket carefully.
        2. Compare it to the provided examples.
        3. Output ONLY the name of the single most appropriate department from the list above.
        4. Do NOT provide any explanation, preamble, or conversational text. Just the department name.

        Predicted Department:
        """
        prompt = ChatPromptTemplate.from_template(template)
        chain = (
            {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain

    def classify_ticket(self, ticket_text: str) -> ClassificationResult:
        """
        Classifies a ticket and determines the source of the information.
        FAISS returns L2 distance, where 0 is a perfect match (low is good).
        """
        print("--- Classifying Ticket ---")
        
        # This method returns (Document, score) tuples, where score is L2 distance.
        docs_with_scores = self.retriever.vectorstore.similarity_search_with_score(ticket_text, k=1)
        
        best_score = docs_with_scores[0][1] if docs_with_scores else 1.0 # 1.0 is a high distance
        
        print(f"Best document L2 distance: {best_score:.4f}")

        # We need a distance threshold. A low distance is good.
        # Let's set a threshold, e.g., < 1.0 might be a reasonable match. This is tunable.
        DISTANCE_THRESHOLD = 1.0 

        if best_score > DISTANCE_THRESHOLD:
            print("Confidence is LOW (distance is high). Falling back to pre-trained knowledge.")
            source = "**Warning:** The model couldn't find a strong match in the knowledge base. This prediction is based on its general knowledge."
        else:
            print("Confidence is HIGH (distance is low). Using RAG context.")
            source = "**Source:** Prediction is based on similar tickets from the knowledge base."

        llm_output = self.rag_chain.invoke(ticket_text)
        
        predicted_queue = "Unclassified"
        for queue in POSSIBLE_QUEUES:
            if queue.lower() in llm_output.lower():
                predicted_queue = queue
                break
        
        return ClassificationResult(
            predicted_queue=predicted_queue,
            source=source,
            confidence_score=best_score
        )
