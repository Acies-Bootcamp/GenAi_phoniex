# In src/infrastructure/graph_store.py

import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from typing import List
from langchain_core.documents import Document

class GraphStore:
    def __init__(self):
        load_dotenv()
        uri = os.getenv("NEO4J_URI")
        user = os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")
        
        if not all([uri, user, password]):
            raise ValueError("NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD must be set in the .env file.")

        print(f"Connecting to Neo4j database at {uri}...")
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        print("Connection established.")

    def close(self):
        if self._driver:
            self._driver.close()
            print("Neo4j connection closed.")

    def run_query(self, query: str, parameters: dict = None):
        with self._driver.session() as session:
            result = session.run(query, parameters)
            return [record for record in result]

    def clear_database(self):
        """Wipes all nodes and relationships from the database."""
        print("Clearing the Neo4j database...")
        query = "MATCH (n) DETACH DELETE n"
        self.run_query(query)
        print("Database cleared.")

    def setup_constraints(self):
        """
        Creates unique constraints on node properties to prevent duplicates.
        This is a best practice for graph data modeling.
        """
        print("Setting up database constraints...")
        # A constraint ensures that a property is unique for all nodes with a certain label.
        self.run_query("CREATE CONSTRAINT ticket_id IF NOT EXISTS FOR (t:Ticket) REQUIRE t.id IS UNIQUE")
        self.run_query("CREATE CONSTRAINT queue_name IF NOT EXISTS FOR (q:Queue) REQUIRE q.name IS UNIQUE")
        self.run_query("CREATE CONSTRAINT priority_name IF NOT EXISTS FOR (p:Priority) REQUIRE p.name IS UNIQUE")
        self.run_query("CREATE CONSTRAINT type_name IF NOT EXISTS FOR (t:Type) REQUIRE t.name IS UNIQUE")
        # We will re-add tags later, so we'll leave that constraint out for now.
        print("Constraints are set.")

    def import_tickets(self, documents: List[Document]):
        """
        Imports a list of ticket documents into the Neo4j graph.
        """
        print(f"Importing {len(documents)} tickets into the graph...")
        
        # This is a single, large Cypher query that is highly optimized for bulk inserts.
        # UNWIND takes a list and processes each item as a row.
        # MERGE finds a node if it exists or creates it if it doesn't. This uses our constraints.
        # This prevents creating duplicate Queue, Priority, or Type nodes.
        query = """
        UNWIND $tickets AS ticket_data
        
        // Create or find the Ticket node
        MERGE (t:Ticket {id: ticket_data.id})
        ON CREATE SET t.subject = ticket_data.subject, t.text = ticket_data.text
        
        // Create or find the Queue node and create a relationship
        MERGE (q:Queue {name: ticket_data.queue})
        MERGE (t)-[:ASSIGNED_TO]->(q)
        
        // Create or find the Priority node and create a relationship
        MERGE (p:Priority {name: ticket_data.priority})
        MERGE (t)-[:HAS_PRIORITY]->(p)
        
        // Create or find the Type node and create a relationship
        MERGE (ty:Type {name: ticket_data.type})
        MERGE (t)-[:IS_TYPE]->(ty)
        """
        
        # We need to transform our Document objects into a list of dictionaries
        # that can be passed as a parameter to the query.
        tickets_params = [
            {
                "id": i, # Assign a simple integer ID
                "subject": doc.metadata.get("original_subject"),
                "text": doc.page_content,
                "queue": doc.metadata.get("queue"),
                "priority": doc.metadata.get("priority"),
                "type": doc.metadata.get("type"),
            }
            for i, doc in enumerate(documents)
        ]
        
        self.run_query(query, parameters={"tickets": tickets_params})
        print("Import complete.")