# In src/infrastructure/data_loader.py

import pandas as pd
from typing import List
from sklearn.model_selection import train_test_split
from langchain_core.documents import Document
from src.utils.text_cleaner import clean_text

def load_and_preprocess_data(file_path: str, test_size: float = 0.2) -> (List[Document], List[Document]):
    """
    Loads data from a CSV, preprocesses it, and splits it into knowledge base
    and evaluation sets.
    """
    print(f"Loading data from {file_path}...")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return [], []

    # --- NEW: Robust Data Cleaning for Null Values ---
    print("Cleaning null values...")
    # Drop rows where 'body' or 'answer' are null, as they are essential.
    df.dropna(subset=['body', 'answer'], inplace=True)
    # Fill any null values in the 'subject' column with an empty string.
    df['subject'].fillna('', inplace=True)
    # ------------------------------------------------

    # --- Data Cleaning and Feature Engineering ---
    print("Preprocessing data...")
    df = df[df['language'] == 'en'].copy()

    df['cleaned_body'] = df['body'].apply(clean_text)
    df['cleaned_answer'] = df['answer'].apply(clean_text)

    # This line is now safe because 'subject' will never be NaN
    df['final_text'] = df['subject'] + " \n\n " + df['cleaned_body'] + " \n\n " + df['cleaned_answer']
    
    documents = [
        Document(
            page_content=row['final_text'],
            metadata={
                'source': file_path,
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
        random_state=42
    )
    
    print(f"Knowledge base size: {len(knowledge_base_docs)} documents")
    print(f"Evaluation set size: {len(evaluation_docs)} documents")
    
    return knowledge_base_docs, evaluation_docs