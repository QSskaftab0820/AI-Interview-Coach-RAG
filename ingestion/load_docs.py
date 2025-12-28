# import os
# from langchain.document_loaders import TextLoader

# def load_documents():
#     docs = []
#     folder = "data/raw_docs"

#     for file in os.listdir(folder):
#         if file.endswith(".txt"):
#             loader = TextLoader(os.path.join(folder, file))
#             docs.extend(loader.load())

#     return docs

import os
from langchain.document_loaders import TextLoader

def load_documents():
    docs = []
    folder = os.path.join("data", "raw_docs")

    for file in os.listdir(folder):
        if file.endswith(".txt"):
            loader = TextLoader(os.path.join(folder, file), encoding="utf-8")
            docs.extend(loader.load())

    return docs
