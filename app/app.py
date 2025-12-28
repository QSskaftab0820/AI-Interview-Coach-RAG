import streamlit as st
from rag_pipeline import build_rag

st.set_page_config(page_title="AI Interview Coach")

st.title("🧠 AI Interview Preparation Coach")

# Build RAG only once
@st.cache_resource
def load_rag():
    return build_rag()

rag = load_rag()

query = st.text_input("Ask an interview question")

if query:
    # Use invoke (NOT rag(query))
    response = rag.invoke(query)

    st.subheader("Answer")
    st.write(response["result"])
