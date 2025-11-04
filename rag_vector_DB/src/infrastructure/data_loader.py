# In src/infrastructure/data_loader.py

import pandas as pd
from typing import List
from sklearn.model_selection import train_test_split
from langchain_core.documents import Document

# We import our custom text cleaner
from src.utils.text_cleaner import clean_text

def load_and_preprocess_data(file_path: str, test_size: float = 0.2) -> (List[Document], List[Document]):
    """
    Loads data from a CSV, preprocesses it, and splits it into knowledge base
    and evaluation sets.

    Args:
        file_path: The path to the CSV file.
        test_size: The proportion of the dataset to allocate to the evaluation set.

    Returns:
        A tuple containing two lists of LangChain Document objects:
        (knowledge_base_documents, evaluation_documents)
    """
    print(f"Loading data from {file_path}...")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return [], []

    # --- Data Cleaning and Feature Engineering ---
    print("Preprocessing data...")
    # CHANGED: Using lowercase 'language' column
    df = df[df['language'] == 'en'].copy()

    # CHANGED: Using lowercase 'body' and 'answer' columns
    df['cleaned_body'] = df['body'].apply(clean_text)
    df['cleaned_answer'] = df['answer'].apply(clean_text)

    # CHANGED: Using lowercase 'subject' column
    df['final_text'] = df['subject'] + " \n\n " + df['cleaned_body'] + " \n\n " + df['cleaned_answer']
    
    # --- Convert to LangChain Document Objects ---
    # The 'page_content' is the main text that will be embedded.
    # The 'metadata' is a dictionary of extra information we want to keep.
    documents = [
        Document(
            page_content=row['final_text'],
            metadata={
                'source': file_path,
                # CHANGED: Using lowercase column names for all metadata
                'queue': row['queue'],
                'priority': row['priority'],
                'type': row['type'],
                'original_subject': row['subject']
            }
        ) for index, row in df.iterrows()
    ]

    # --- Split Data ---
    print(f"Splitting data into knowledge base and evaluation sets (test_size={test_size})...")
    knowledge_base_docs, evaluation_docs = train_test_split(
        documents,
        test_size=test_size,
        random_state=42 # for reproducibility
    )
    
    print(f"Knowledge base size: {len(knowledge_base_docs)} documents")
    print(f"Evaluation set size: {len(evaluation_docs)} documents")
    
    return knowledge_base_docs, evaluation_docs