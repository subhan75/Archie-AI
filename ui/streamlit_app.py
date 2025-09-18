import streamlit as st
import os
import sys

# Add parent directory to Python path to find the app module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ingest import ingest
from app.query import query_rag
from app.config import DATA_PATH

st.set_page_config(page_title="Archie AI", layout="wide")

st.title("📘 Archie AI")
st.write("Query your PDFs or TXT docs with LLaMA 3.2 + RAG")

# File upload
st.sidebar.header("Upload Document")
uploaded_file = st.sidebar.file_uploader("Choose a TXT or PDF", type=["txt", "pdf"])

if uploaded_file is not None:
    file_path = os.path.join(DATA_PATH, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if st.sidebar.button("Ingest Document"):
        with st.spinner("Processing and ingesting..."):
            msg = ingest(file_path)
        st.sidebar.success(msg)

# Query input
st.header("Ask a Question")
query = st.text_input("Enter your question here:")

if st.button("Get Answer"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            response = query_rag(query)

        st.subheader("Answer")
        st.write(response["answer"])

        st.subheader("Sources")
        for src in response["sources"]:
            st.write(f"- {src}")
