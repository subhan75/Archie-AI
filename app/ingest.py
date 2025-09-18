import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from app.config import DATA_PATH, CHROMA_PATH, EMBEDDING_MODEL

def load_documents(file_path: str):
    """Load TXT or PDF documents."""
    ext = os.path.splitext(file_path)[-1].lower()
    if ext == ".txt":
        return TextLoader(file_path).load()
    elif ext == ".pdf":
        return PyPDFLoader(file_path).load()
    else:
        raise ValueError("Unsupported file type. Only .txt and .pdf are supported.")

def ingest(file_path: str):
    """Ingest document into ChromaDB."""
    documents = load_documents(file_path)

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # Store in ChromaDB
    db = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_PATH)
    db.persist()
    return f"Ingested {len(chunks)} chunks from {file_path}"

