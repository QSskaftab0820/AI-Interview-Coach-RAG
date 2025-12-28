# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from load_docs import load_documents

# def chunk_documents():
#     docs = load_documents()

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=50
#     )

#     chunks = splitter.split_documents(docs)
#     return chunks

from langchain.text_splitter import RecursiveCharacterTextSplitter
from ingestion.load_docs import load_documents

def chunk_documents():
    docs = load_documents()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return splitter.split_documents(docs)
