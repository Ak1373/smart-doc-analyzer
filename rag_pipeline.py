import os
import streamlit as st
from dotenv import load_dotenv

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

# Community modules
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

# OpenAI modules
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# Load local environment variables
load_dotenv()

# Streamlit Cloud secrets
if "OPENAI_API_KEY" in st.secrets:
    os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]

VECTOR_DB_PATH = "vector_store"


# Load PDFs
def load_and_process_pdfs(data_path="data"):

    documents = []

    for file in os.listdir(data_path):

        if file.endswith(".pdf"):

            pdf_path = os.path.join(data_path, file)

            loader = PyPDFLoader(pdf_path)

            documents.extend(loader.load())

    return documents


# Create embeddings + vector DB
def create_vector_store(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    vectorstore.save_local(VECTOR_DB_PATH)

    return vectorstore


# Load existing vector DB
def load_vector_store():

    embeddings = OpenAIEmbeddings()

    return FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )


# Build QA chain
def build_qa_chain(vectorstore):

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    return qa_chain


# Initialize complete RAG pipeline
def initialize_rag():

    if not os.path.exists(VECTOR_DB_PATH):

        docs = load_and_process_pdfs()

        if not docs:
            raise ValueError(
                "No PDF files found inside data/ folder"
            )

        vectorstore = create_vector_store(docs)

    else:
        vectorstore = load_vector_store()

    return build_qa_chain(vectorstore)