import os
import streamlit as st
from dotenv import load_dotenv

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

# Load environment variables (for local use)
load_dotenv()

# ✅ Set API key (works for both local + Streamlit Cloud)
if "OPENAI_API_KEY" in st.secrets:
    os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]

VECTOR_DB_PATH = "vector_store"


def load_and_process_pdfs(data_path="data"):
    documents = []

    for file in os.listdir(data_path):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(data_path, file))
            documents.extend(loader.load())

    return documents


def create_vector_store(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTOR_DB_PATH)

    return vectorstore


def load_vector_store():
    embeddings = OpenAIEmbeddings()
    return FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )


def build_qa_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatOpenAI(
        temperature=0,
        model_name="gpt-4o-mini"
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    return qa_chain


def initialize_rag():
    # If vector DB doesn't exist → create it
    if not os.path.exists(VECTOR_DB_PATH):
        docs = load_and_process_pdfs()

        if not docs:
            raise ValueError("No PDFs found in the data/ folder")

        vectorstore = create_vector_store(docs)
    else:
        vectorstore = load_vector_store()

    return build_qa_chain(vectorstore)