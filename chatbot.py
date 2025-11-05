import streamlit as st
import torch
import warnings
import re
import os
import textwrap
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import networkx as nx
from concurrent.futures import ThreadPoolExecutor
import time
from io import BytesIO

warnings.filterwarnings('ignore')

# 🎨 PAGE CONFIGURATION

st.set_page_config(
    page_title="Medical Diagnosis Chatbot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 🎨 CUSTOM CSS

st.markdown("""
<style>
    /* Main theme */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Chat container */
    .chat-container {
        background: white;
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    
    /* User message */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 15px 20px;
        border-radius: 20px 20px 5px 20px;
        margin: 10px 0;
        max-width: 80%;
        float: right;
        clear: both;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    
    /* Bot message */
    .bot-message {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 15px 20px;
        border-radius: 20px 20px 20px 5px;
        margin: 10px 0;
        max-width: 80%;
        float: left;
        clear: both;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    
    /* Stats card */
    .stats-card {
        background: white;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        text-align: center;
        margin: 10px 0;
    }
    
    .stats-number {
        font-size: 36px;
        font-weight: bold;
        color: #667eea;
    }
    
    .stats-label {
        color: #666;
        font-size: 14px;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 10px 30px;
        border-radius: 25px;
        font-weight: bold;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    
    /* File uploader */
    .uploadedFile {
        background: white;
        border-radius: 10px;
        padding: 10px;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# 🔧 INITIALIZE SESSION STATE

if 'initialized' not in st.session_state:
    st.session_state.initialized = False
    st.session_state.chat_history = []
    st.session_state.model = None
    st.session_state.tokenizer = None
    st.session_state.embedding_model = None
    st.session_state.collection = None
    st.session_state.graph = nx.DiGraph()
    st.session_state.processing = False


# 🤖 MODEL LOADING

@st.cache_resource
def load_models():
    """Load all models (cached)"""
    with st.spinner("🔄 Loading AI models... This may take a moment..."):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", 
            trust_remote_code=True
        )
        
        # Load model
        try:
            if torch.cuda.is_available():
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True
                )
                model = AutoModelForCausalLM.from_pretrained(
                    "Qwen/Qwen2.5-1.5B-Instruct",
                    quantization_config=bnb_config,
                    device_map="auto",
                    trust_remote_code=True
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    "Qwen/Qwen2.5-1.5B-Instruct",
                    torch_dtype=torch.float32,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
                model = model.to(device)
                model.eval()
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return None, None, None, device
        
        # Load embedding model
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
        embedding_model.eval()
        
        # Initialize ChromaDB
        chroma_client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            allow_reset=True,
            is_persistent=False
        ))
        collection = chroma_client.get_or_create_collection("medical_kb")
        
        return model, tokenizer, embedding_model, collection, device


# 📄 FILE PROCESSING

def read_file_content(file_bytes, file_name):
    """Read file content from uploaded file"""
    ext = os.path.splitext(file_name)[1].lower()
    text = ""
    
    try:
        if ext in [".txt", ".md"]:
            text = file_bytes.decode("utf-8", errors="ignore")
        elif ext == ".pdf":
            from PyPDF2 import PdfReader
            pdf_file = BytesIO(file_bytes)
            reader = PdfReader(pdf_file)
            max_pages = min(len(reader.pages), 500)
            text = "\n".join([reader.pages[i].extract_text() or "" for i in range(max_pages)])
        elif ext == ".docx":
            from docx import Document
            doc = Document(BytesIO(file_bytes))
            text = "\n".join([para.text for para in doc.paragraphs])
        elif ext == ".csv":
            df = pd.read_csv(BytesIO(file_bytes))
            text = df.astype(str).to_string(index=False)
        elif ext in [".xls", ".xlsx"]:
            df = pd.read_excel(BytesIO(file_bytes))
            text = df.astype(str).to_string(index=False)
        else:
            return None
        return text.strip()
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")
        return None

def extract_entities(text):
    """Extract medical entities"""
    entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
    non_medical = {'The', 'This', 'That', 'These', 'Those', 'What', 'When', 'Where', 
                   'Why', 'How', 'Who', 'Which', 'With', 'From', 'Into', 'During',
                   'Including', 'Through', 'Between', 'After', 'Before'}
    entities = [e for e in entities if e not in non_medical][:10]
    
    if len(entities) >= 2:
        for i in range(min(len(entities) - 1, 5)):
            st.session_state.graph.add_edge(entities[i], entities[i + 1], relation="related_to")
    
    return len(entities)

def process_file(file, collection, embedding_model):
    """Process uploaded file"""
    file_bytes = file.read()
    text = read_file_content(file_bytes, file.name)
    
    if not text:
        return 0, 0
    
    chunks = textwrap.wrap(text, width=800, replace_whitespace=False)
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    batch_size = 32
    total_entities = 0
    processed = 0
    
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i + batch_size]
        batch_ids = [f"{file.name}_chunk{j}" for j in range(i, i + len(batch_chunks))]
        
        # Encode embeddings
        embeddings = embedding_model.encode(batch_chunks, show_progress_bar=False)
        
        # Add to ChromaDB
        collection.add(
            embeddings=embeddings.tolist(),
            documents=batch_chunks,
            ids=batch_ids
        )
        
        # Extract entities
        for chunk in batch_chunks:
            total_entities += extract_entities(chunk)
        
        processed += len(batch_chunks)
        progress = min(processed / len(chunks), 1.0)
        progress_bar.progress(progress)
        status_text.text(f"Processing: {processed}/{len(chunks)} chunks")
    
    progress_bar.empty()
    status_text.empty()
    
    return len(chunks), total_entities

# ============================================================
# 💬 CHATBOT LOGIC
# ============================================================
def retrieve_from_vectordb(query, collection, embedding_model, n_results=3):
    """Retrieve from VectorDB"""
    try:
        with torch.no_grad():
            q_emb = embedding_model.encode(query, show_progress_bar=False).tolist()
        res = collection.query(query_embeddings=[q_emb], n_results=n_results)
        documents = res['documents'][0] if res['documents'] else []
        distances = res['distances'][0] if 'distances' in res and res['distances'] else []
        return documents, distances
    except:
        return [], []

def check_relevance(query, docs, distances):
    """Check if query is medical"""
    if not docs or not distances:
        return False
    
    min_distance = min(distances) if distances else float('inf')
    non_medical = ['python', 'code', 'programming', 'computer', 'software', 
                   'game', 'movie', 'food', 'recipe', 'sports', 'weather']
    
    if any(kw in query.lower() for kw in non_medical) and min_distance > 1.0:
        return False
    
    return min_distance < 1.2

def generate_response(query, model, tokenizer, collection, embedding_model, device):
    """Generate chatbot response"""
    docs, distances = retrieve_from_vectordb(query, collection, embedding_model)
    
    if not check_relevance(query, docs, distances):
        return "I'm a medical diagnosis assistant. I can only answer medical questions from the uploaded documents."
    
    context = ' '.join(docs[:2])[:600]
    
    prompt = f"""<|system|>Medical assistant. Give brief diagnosis.<|end|>
<|user|>Context: {context}
Symptoms: {query}
Diagnosis:<|end|>
<|assistant|>"""
    
    try:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=800).to(device)
        
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.6,
                top_p=0.85,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                num_beams=1
            )
        
        response = tokenizer.decode(out[0], skip_special_tokens=True)
        
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1]
        
        response = re.sub(r'<\|.*?\|>', '', response).strip()
        
        if not response or len(response) < 10:
            return "Based on your symptoms, this appears to be a common condition. Please consult a doctor for proper diagnosis."
        
        sentences = response.split('.')[:2]
        return '. '.join(sentences) + '.'
    except Exception as e:
        return f"Error generating response: {str(e)}"


# 🎨 MAIN APP

def main():
    # Header
    st.markdown("""
    <div style='text-align: center; padding: 20px; background: white; border-radius: 15px; margin-bottom: 20px;'>
        <h1 style='color: #667eea; margin: 0;'>🏥 Medical Diagnosis Chatbot</h1>
        <p style='color: #666; margin: 10px 0 0 0;'>AI-Powered Hybrid System: VectorDB + Knowledge Graph</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 📁 Upload Medical Documents")
        
        uploaded_files = st.file_uploader(
            "Upload PDF, DOCX, TXT, CSV, or Excel files",
            type=['pdf', 'docx', 'txt', 'csv', 'xlsx', 'xls'],
            accept_multiple_files=True,
            help="Upload your medical documents to train the chatbot"
        )
        
        if st.button("🚀 Process Documents", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one file!")
            else:
                # Load models
                model, tokenizer, embedding_model, collection, device = load_models()
                
                if model is None:
                    st.error("Failed to load models!")
                    return
                
                st.session_state.model = model
                st.session_state.tokenizer = tokenizer
                st.session_state.embedding_model = embedding_model
                st.session_state.collection = collection
                st.session_state.device = device
                
                # Process files
                total_chunks = 0
                total_entities = 0
                
                for file in uploaded_files:
                    st.info(f"📄 Processing: {file.name}")
                    chunks, entities = process_file(file, collection, embedding_model)
                    total_chunks += chunks
                    total_entities += entities
                    st.success(f"✅ {file.name}: {chunks} chunks, {entities} entities")
                
                st.session_state.initialized = True
                st.balloons()
        
        st.markdown("---")
        
        # System Stats
        if st.session_state.initialized:
            st.markdown("### 📊 System Statistics")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                <div class='stats-card'>
                    <div class='stats-number'>{st.session_state.collection.count()}</div>
                    <div class='stats-label'>Vector DB Chunks</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class='stats-card'>
                    <div class='stats-number'>{len(st.session_state.graph.nodes())}</div>
                    <div class='stats-label'>KG Entities</div>
                </div>
                """, unsafe_allow_html=True)
            
            device_status = "🟢 GPU" if torch.cuda.is_available() else "🔵 CPU"
            st.info(f"**Device:** {device_status}")
        
        st.markdown("---")
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    
    # Main chat area
    if not st.session_state.initialized:
        st.info("👈 Please upload medical documents from the sidebar to get started!")
        
        # Show example
        with st.expander("💡 How to use this chatbot"):
            st.markdown("""
            1. **Upload Documents**: Upload your medical PDFs, documents, or text files from the sidebar
            2. **Process Files**: Click "Process Documents" to train the AI
            3. **Ask Questions**: Type your symptoms or medical questions in the chat
            4. **Get Diagnosis**: Receive AI-powered medical insights based on your documents
            
            **Example Questions:**
            - "I have fever and cough, what could it be?"
            - "What are the symptoms of diabetes?"
            - "How to treat high blood pressure?"
            """)
    else:
        # Chat container
        chat_container = st.container()
        
        # Display chat history
        with chat_container:
            for message in st.session_state.chat_history:
                if message['role'] == 'user':
                    st.markdown(f"""
                    <div class='user-message'>
                        <strong>You:</strong> {message['content']}
                    </div>
                    <div style='clear: both;'></div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='bot-message'>
                        <strong>🤖 Bot:</strong> {message['content']}
                    </div>
                    <div style='clear: both;'></div>
                    """, unsafe_allow_html=True)
        
        # Chat input
        st.markdown("---")
        
        col1, col2 = st.columns([5, 1])
        
        with col1:
            user_input = st.text_input(
                "Ask about your symptoms...",
                placeholder="E.g., I have fever and headache",
                label_visibility="collapsed",
                key="user_input"
            )
        
        with col2:
            send_button = st.button("Send 📤", use_container_width=True)
        
        if send_button and user_input:
            # Add user message
            st.session_state.chat_history.append({
                'role': 'user',
                'content': user_input
            })
            
            # Generate response
            with st.spinner("🤔 Analyzing your symptoms..."):
                start_time = time.time()
                response = generate_response(
                    user_input,
                    st.session_state.model,
                    st.session_state.tokenizer,
                    st.session_state.collection,
                    st.session_state.embedding_model,
                    st.session_state.device
                )
                response_time = time.time() - start_time
            
            # Add bot response
            st.session_state.chat_history.append({
                'role': 'bot',
                'content': f"{response} ⏱️ ({response_time:.2f}s)"
            })
            
            st.rerun()

if __name__ == "__main__":
    main()