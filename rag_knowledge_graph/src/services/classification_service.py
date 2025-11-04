# In src/services/classification_service.py

from langchain_core.runnables import Runnable
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from typing import List

from src.infrastructure.graph_store import GraphStore
from src.domain.ticket import ClassificationResult

POSSIBLE_QUEUES = [
    "Technical Support", "Customer Service", "Billing and Payments",
    "Product Support", "IT Support", "Returns and Exchanges",
    "Sales and Pre-Sales", "Human Resources", "Service Outages and Maintenance",
    "General Inquiry"
]

class TicketClassificationService:
    def __init__(self, llm: BaseChatModel, graph_store: GraphStore):
        self.llm = llm
        self.graph_store = graph_store
        
    def _extract_entities(self, ticket_text: str) -> dict:
        print("Step 1: Extracting entities from ticket text...")
        
        # ### CRITICAL FIX #1: Correct the possible values in the prompt ###
        extraction_prompt = ChatPromptTemplate.from_template(
            """
            You are a data extraction system. Your only job is to extract 'priority' and 'type' from an IT ticket.
            The possible values for 'priority' are: 'low', 'medium', 'high'.
            The possible values for 'type' are: 'incident', 'request', 'problem', 'change'.

            Ticket Text:
            {ticket_text}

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
            entities = {k: v for k, v in entities.items() if v is not None}
            print(f"Extracted entities: {entities}")
            return entities
        except Exception as e:
            print(f"Error during entity extraction: {e}")
            return {}

    # ### CRITICAL FIX #2: A flexible, correct Cypher query ###
    def _find_similar_tickets(self, entities: dict) -> List[dict]:
        print("Step 2: Finding similar tickets in the graph...")
        
        if not entities:
            print("No entities to search for. Returning empty context.")
            return []

        # This query is much more flexible and correct.
        # 1. It finds any Priority or Type node whose name matches one of our extracted entities.
        # 2. It then finds any Ticket connected to ANY of these matched entity nodes.
        # 3. This correctly handles the OR logic at the graph structure level.
        query = """
        // Find the entity nodes (Priority or Type) that match our parameters
        MATCH (e)
        WHERE (e:Priority OR e:Type) AND e.name IN $entity_values
        
        // Find tickets connected to ANY of these entity nodes
        WITH e
        MATCH (t:Ticket)-[]->(e)
        
        // Get the queue for those tickets to use as context
        WITH t
        MATCH (t)-[:ASSIGNED_TO]->(q:Queue)
        
        RETURN t.text AS ticket_text, q.name AS queue
        LIMIT 5
        """
        
        # We pass the values from our entities dictionary as a list
        entity_values = [v.lower() for v in entities.values()]
        params = {"entity_values": entity_values}
        
        print(f"Constructed Cypher Query: {query}")
        print(f"Query Parameters: {params}")
        
        results = self.graph_store.run_query(query, parameters=params)
        
        print(f"Found {len(results)} similar tickets in the graph.")
        
        return results

    def _generate_final_classification(self, ticket_text: str, context_docs: List[dict]) -> str:
        """
        Uses the retrieved context to generate the final classification using a
        very strict, non-conversational prompt.
        """
        print("Step 3: Generating final classification...")
        
        if not context_docs:
            context_str = "No relevant examples were found in the knowledge base."
        else:
            formatted_examples = []
            for doc in context_docs:
                example = (
                    f"Example Ticket Text:\n{doc['ticket_text']}\n"
                    f"Correct Department for this example: {doc['queue']}"
                )
                formatted_examples.append(example)
            context_str = "\n\n---\n\n".join(formatted_examples)
        
        # ### THE FINAL, STRICTEST PROMPT ###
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
        
        # We also need to add the max_tokens limit to this LLM call,
        # which means we should adjust our llm_generator.py to create
        # two versions of the LLM. Let's do that for a complete fix.
        # For now, we will assume the LLM object is the one from the generator.
        generation_chain = generation_prompt | self.llm | StrOutputParser()
        
        result = generation_chain.invoke({
            "context": context_str,
            "question": ticket_text,
            "departments": ", ".join(POSSIBLE_QUEUES)
        })
        return result

    def classify_ticket(self, ticket_text: str) -> ClassificationResult:
        # This orchestration logic is correct.
        entities = self._extract_entities(ticket_text)
        context_docs = self._find_similar_tickets(entities)
        predicted_queue_raw = self._generate_final_classification(ticket_text, context_docs)
        
        print(f"RAW LLM GENERATION OUTPUT: '{predicted_queue_raw}'")
        predicted_queue = "Unclassified"
        for queue in POSSIBLE_QUEUES:
            if queue.lower() in predicted_queue_raw.lower():
                predicted_queue = queue
                break
        
        print(f"Final Predicted Queue: {predicted_queue}")
        
        source = "✅ **Source:** Prediction is based on tickets with similar properties from the Knowledge Graph."
        if not context_docs:
            source = "⚠️ **Warning:** No similar tickets found. Prediction is based on the model's general knowledge."
            
        return ClassificationResult(
            predicted_queue=predicted_queue,
            source=source,
            confidence_score=len(context_docs)
        )