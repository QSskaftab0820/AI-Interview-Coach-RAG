from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from retriever import get_retriever


def build_rag():
    # Load retriever (FAISS)
    retriever = get_retriever()

    # Load Ollama LLM
    llm = Ollama(
        model="mistral",
        temperature=0
    )

    # STRICT prompt to force document-only answers
    STRICT_PROMPT = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are an AI Interview Preparation Coach.

The user is asking for the BEST CANDIDATE ANSWER to an INTERVIEW QUESTION.
DO NOT answer as yourself.
DO NOT describe the AI.
ONLY generate the answer that a candidate should say in an interview.

You MUST use ONLY the information provided in the CONTEXT.
If the answer is not found in the context, respond exactly with:
"❌ This interview question is not covered in my preparation material."

Context:
{context}

Interview Question:
{question}

Candidate Answer:
"""
    )

    # Build RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type_kwargs={"prompt": STRICT_PROMPT},
        return_source_documents=True
    )

    return qa_chain
