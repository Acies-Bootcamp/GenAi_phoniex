# In src/domain/ticket.py
from dataclasses import dataclass
from typing import List

# We are expanding this to include the source of the classification
@dataclass
class ClassificationResult:
    predicted_queue: str
    source: str  # Will be 'RAG' or 'Fallback: Pre-trained Knowledge'
    confidence_score: float # The similarity score of the best document