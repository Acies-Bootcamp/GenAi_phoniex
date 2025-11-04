# In src/services/classification_service.py

from langchain_core.runnables import Runnable
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.retrievers import BaseRetriever
from typing import List, Dict

from src.infrastructure.graph_store import GraphStore
from src.domain.ticket import ClassificationResult

POSSIBLE_QUEUES = [
    "Technical Support", "Customer Service", "Billing and Payments",
    "Product Support", "IT Support", "Returns and Exchanges",
    "Sales and Pre-Sales", "Human Resources", "Service Outages and Maintenance",
    "General Inquiry"
]

class TicketClassificationService:
    def __init__(self, llm: BaseChatModel, vector_retriever: BaseRetriever, graph_store: GraphStore):
        """
        Initializes the service with all necessary components for a hybrid approach.
        """
        self.llm = llm
        self.vector_retriever = vector_retriever
        self.graph_store = graph_store

    def _get_semantic_candidates(self, ticket_text: str, k: int = 20) -> List[Dict]:
        """Retrieves candidate documents based on semantic similarity."""
        print(f"Step 1a: Retrieving top {k} semantic candidates...")
        docs = self.vector_retriever.invoke(ticket_text)
        # We need a consistent format: a list of dictionaries with a unique id, text, and source
        return [{"id": f"vec_{i}", "text": doc.page_content, "source": "vector"} for i, doc in enumerate(docs)]

    def _get_structured_candidates(self, ticket_text: str, k: int = 20) -> List[Dict]:
        """Retrieves candidate documents based on structured graph search."""
        print("Step 1b: Retrieving structured candidates...")
        entities = self._extract_entities(ticket_text)
        if not entities:
            return []
        
        query = """
        MATCH (e) WHERE (e:Priority OR e:Type) AND e.name IN $entity_values
        WITH e
        MATCH (t:Ticket)-[]->(e)
        WITH t
        MATCH (t)-[:ASSIGNED_TO]->(q:Queue)
        RETURN t.id AS id, t.text AS text, q.name AS queue
        LIMIT $k
        """
        entity_values = [v.lower() for v in entities.values()]
        params = {"entity_values": entity_values, "k": k}
        
        results = self.graph_store.run_query(query, parameters=params)
        # Convert Neo4j records to a consistent dictionary format with a unique id and source
        return [{"id": f"graph_{record['id']}", "text": record["text"], "queue": record["queue"], "source": "graph"} for record in results]

    def _extract_entities(self, ticket_text: str) -> dict:
        """Helper to extract entities for the graph search."""
        extraction_prompt = ChatPromptTemplate.from_template(
            """
            You are a data extraction system. Your only job is to extract 'priority' and 'type' from an IT ticket.
            The possible values for 'priority' are: 'low', 'medium', 'high'.
            The possible values for 'type' are: 'incident', 'request', 'problem', 'change'.
            Ticket Text: {ticket_text}
            Instructions:
            1. Analyze the text.
            2. Output ONLY a valid JSON object with the keys 'priority' and 'type'.
            3. If a value is not found, use null.
            4. Do NOT include any other text, explanation, or markdown formatting.
            JSON Output:
            """
        )
        extraction_chain = extraction_prompt | self.llm | JsonOutputParser()
        try:
            entities = extraction_chain.invoke({"ticket_text": ticket_text})
            return {k: v for k, v in entities.items() if v is not None}
        except Exception:
            return {}

    def _rerank_candidates(self, semantic_docs: List[Dict], structured_docs: List[Dict], k: int = 60) -> List[Dict]:
        """
        Combines and re-ranks documents using Reciprocal Rank Fusion (RRF).
        """
        print("Step 2: Re-ranking candidates using RRF...")
        fused_scores = {}
        
        # Combine all documents into a single dictionary by ID to de-duplicate
        all_docs = {doc["id"]: doc for doc in semantic_docs}
        all_docs.update({doc["id"]: doc for doc in structured_docs})

        # Process semantic search results
        for i, doc in enumerate(semantic_docs):
            doc_id = doc["id"]
            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0
            fused_scores[doc_id] += 1.0 / (k + i)

        # Process structured search results
        for i, doc in enumerate(structured_docs):
            doc_id = doc["id"]
            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0
            # Give a slight boost to graph results as they are more precise
            fused_scores[doc_id] += 1.2 / (k + i)

        # Create a list of (document, score) tuples and sort it
        reranked_results = [(all_docs[doc_id], score) for doc_id, score in fused_scores.items()]
        reranked_results.sort(key=lambda x: x[1], reverse=True)
        
        print(f"Re-ranked {len(reranked_results)} unique documents.")
        # Return just the document part of the sorted list
        return [item[0] for item in reranked_results]

    def _generate_final_classification(self, ticket_text: str, context_docs: List[Dict]) -> str:
        """Generates the final classification based on the re-ranked context."""
        print("Step 3: Generating final classification...")
        if not context_docs:
            context_str = "No relevant examples were found in the knowledge base."
        else:
            formatted_examples = []
            for doc in context_docs:
                # The queue is only present for docs from the graph search.
                # This provides a richer context when available.
                queue = doc.get("queue", "N/A") 
                example = (f"Example Ticket Text:\n{doc['text']}\n"
                           f"Correct Department for this example: {queue}")
                formatted_examples.append(example)
            context_str = "\n\n---\n\n".join(formatted_examples)
            
        generation_prompt = ChatPromptTemplate.from_template(
            """
            You are a ticket classification engine. Your sole function is to output the name of an IT department.
            [START OF CONTEXT]
            Here are examples of correctly classified tickets:
            {context}
            [END OF CONTEXT]
            [START OF NEW TICKET TO CLASSIFY]
            {question}
            [END OF NEW TICKET TO CLASSIFY]
            Based on the examples in the context, what is the single correct department for the new ticket?
            The only valid departments are: {departments}.
            Your response must be ONLY the name of the department and nothing else. Do not add any explanation or introductory text.
            Department Name:
            """
        )
        
        generation_chain = generation_prompt | self.llm | StrOutputParser()
        result = generation_chain.invoke({
            "context": context_str,
            "question": ticket_text,
            "departments": ", ".join(POSSIBLE_QUEUES)
        })
        return result

    def classify_ticket(self, ticket_text: str) -> ClassificationResult:
        """
        Orchestrates the full Hybrid RAG workflow.
        """
        semantic_docs = self._get_semantic_candidates(ticket_text)
        structured_docs = self._get_structured_candidates(ticket_text)
        
        reranked_docs = self._rerank_candidates(semantic_docs, structured_docs)
        
        final_context_docs = reranked_docs[:5]
        
        predicted_queue_raw = self._generate_final_classification(ticket_text, final_context_docs)
        
        predicted_queue = "Unclassified"
        for queue in POSSIBLE_QUEUES:
            if queue.lower() in predicted_queue_raw.lower():
                predicted_queue = queue
                break
        
        print(f"Final Predicted Queue: {predicted_queue}")
        
        source = " **Source:** Hybrid Search (Semantic + Graph)"
        if not final_context_docs:
            source = " **Warning:** No context found. Prediction is based on the model's general knowledge."
            
        return ClassificationResult(
            predicted_queue=predicted_queue,
            source=source,
            confidence_score=len(final_context_docs)
        )