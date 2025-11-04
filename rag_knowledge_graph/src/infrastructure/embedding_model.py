from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings

def get_embedding_model() -> Embeddings:
    """
    Initializes and returns the sentence-transformer embedding model.
    
    This function wraps the HuggingFaceEmbeddings class to provide a consistent
    interface for getting the embedding model.
    
    Returns:
        An instance of the embedding model compliant with LangChain's Embeddings interface.
    """
    model_name = "all-MiniLM-L6-v2"
    
    # Specify that the model should run on the CPU
    # If you have a GPU, you can change this to 'cuda'
    model_kwargs = {'device': 'cpu'}
    
    # Set encode_kwargs to normalize the embeddings. Normalizing means converting
    # the vector's length to 1, which is often better for similarity calculations.
    encode_kwargs = {'normalize_embeddings': True}
    
    print(f"Loading embedding model: {model_name}...")
    
    embedding_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    
    print("Embedding model loaded successfully.")
    return embedding_model