import os, certifi
from dotenv import load_dotenv
import streamlit as st

from pypdf import PdfReader 
from langchain.embeddings.base  import Embeddings 
from langchain_community.vectorstores import Chroma 
from langchain_openai import ChatOpenAI 
from langchain_classic.chains import create_retrieval_chain 
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter 
from langchain_classic.schema import HumanMessage
from langchain_classic.chains import RetrievalQA

# Cargar API Key
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
#print(api_key)
st.title("Demo AI Agent RAG con PDFs")
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

#C:\Users\KL393NF\AppData\Roaming\Python\Python311\site-packages\certifi\cacert.pem

# Iniciar conversación
st.subheader("Chat normal (sin PDF)")
user_input = st.text_input("Escribe tu pregunta aquí:")

# Mantener estado del RAG
if "rag_initialized" not in st.session_state:
    st.session_state.rag_initialized = False
if "qa" not in st.session_state:
    st.session_state.qa = None

# Función para inicializar RAG
def initialize_rag(uploaded_file):
    # Leer PDF
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text

    # Dividir texto en chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_text(text)

    # Crear embeddings y base vectorial
    embeddings = OpenAIEmbeddings()
    db = Chroma.from_texts(chunks, embeddings)
    retriever = db.as_retriever()

    # LLM y QA
    llm = ChatOpenAI(model_name="gpt-4o-mini")
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )
    return qa

# Manejo de preguntas del usuario
if user_input:
    if st.session_state.rag_initialized:
        # Usar RAG
        respuesta = st.session_state.qa.run(user_input)
    else:
        # Chat normal
        llm = ChatOpenAI(model_name="gpt-4o-mini")

        respuesta = llm.invoke([HumanMessage(content=user_input)]).content


    st.write("💬 Respuesta:", respuesta)

# Subida de PDF
st.subheader("Sube un PDF para mejorar la respuesta")
uploaded_file = st.file_uploader("Sube tu PDF aquí", type=["pdf"])

if uploaded_file is not None:
    st.session_state.qa = initialize_rag(uploaded_file)
    st.session_state.rag_initialized = True
    st.success("PDF cargado y analizado. Ahora haz tu pregunta de nuevo.")
