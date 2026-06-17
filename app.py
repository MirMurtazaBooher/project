import os
import streamlit as st
from groq import Groq

# Import LangChain PDF and Vector DB components
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Initialize Groq Client (Reads from system environment)
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Define a local folder name where the database will store vectors permanently
DB_DIR = "parc_vector_db"
PDF_FILE = "plant_disease.pdf"

# --- BACKEND RAG SETUP (Executes once and caches resource) ---
@st.cache_resource
def load_parc_pdf_database():
    """Loads PARC PDF, creates chunks/embeddings, and saves into a persistent local database."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Check if vector database already exists locally to save loading time
    if os.path.exists(DB_DIR) and len(os.listdir(DB_DIR)) > 0:
        vector_store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
        return vector_store

    # If database doesn't exist, process the PDF
    if not os.path.exists(PDF_FILE):
        return None
        
    with st.spinner("Processing PARC Plant Disease PDF Manual... Please wait (This happens only once)."):
        # 1. Load the PDF Document
        loader = PyPDFLoader(PDF_FILE)
        documents = loader.load()
        
        # 2. Chunk the text into readable fragments
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
        chunks = text_splitter.split_documents(documents)
        
        # 3. Generate vectors and save them into the local directory permanently
        vector_store = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
        return vector_store

# Initialize or connect to the database
vector_db = load_parc_pdf_database()

# --- FRONTEND UI SETUP (Streamlit) ---
st.set_page_config(page_title="AgriDoctor - PARC Expert", page_icon="🌾")
st.title("🌾 AgriDoctor (PARC Edition)")
st.subheader("Official Pakistan Agricultural Research Council Advisory System")
st.markdown("Ask questions about any major Pakistani crop or disease mentioned in the manual.")

# Manage Chat History using Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# Loop to display old conversation on UI re-run
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User Chat Input
user_input = st.chat_input("e.g., What are the symptoms of Red Rot in Sugarcane?")

if user_input:
    # Append user question to history
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    try:
        # --- DYNAMIC RETRIEVAL STEP FROM PDF ---
        if vector_db is not None:
            # Look up the top 3 most relevant pages/sections from PARC Manual
            relevant_docs = vector_db.similarity_search(user_input, k=3)
            # Combine the pages content into a clear context block
            context = "\n\n--- Page Reference ---\n".join([doc.page_content for doc in relevant_docs])
        else:
            context = "PARC Manual PDF file not detected. Answering from backup baseline data."

        # Setup system prompt with local data constraints
        prompt = f"""
        You are a senior agricultural scientist acting as the official AgriDoctor advisor.
        Your answers must align precisely with the Pakistani agricultural standards found in the reference text.

        Reference Technical Manual Context:
        {context}

        Farmer's Question: {user_input}

        Instructions:
        1. Prioritize and use the facts provided in the Technical Manual Context above to formulate the answer.
        2. If the context does not contain enough specific data, you may complement it with your baseline agricultural knowledge, but explicitly prioritize local Pakistani methodologies (e.g., organic controls, local chemical practices).
        3. Structure your advice nicely using bullet points: Causal Organism, Key Identification Symptoms, Control/Treatment Measures.
        """

        # Call Groq API endpoint
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        bot_reply = response.choices[0].message.content

    except Exception as e:
        bot_reply = f" System Error: {str(e)}"

    # Add AI response to session state history and render
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})
    with st.chat_message("assistant"):
        st.markdown(bot_reply)
        