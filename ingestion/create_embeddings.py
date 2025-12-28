# from langchain.embeddings import HuggingFaceEmbeddings
# from langchain.vectorstores import FAISS
# from chunk_docs import chunk_documents

# def create_vector_store():
#     chunks = chunk_documents()

#     embeddings = HuggingFaceEmbeddings(
#         model_name="sentence-transformers/all-MiniLM-L6-v2"
#     )

#     vector_store = FAISS.from_documents(chunks, embeddings)
#     vector_store.save_local("embeddings/vector_store")

# if __name__ == "__main__":
#     create_vector_store()

import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from ingestion.chunk_docs import chunk_documents

def create_vector_store():
    chunks = chunk_documents()

    if len(chunks) == 0:
        raise ValueError("❌ No documents loaded. Check data/raw_docs")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(chunks, embeddings)

    save_path = os.path.join("embeddings", "vector_store")
    os.makedirs(save_path, exist_ok=True)

    vector_store.save_local(save_path)

    print("✅ FAISS index created successfully")

if __name__ == "__main__":
    create_vector_store()

