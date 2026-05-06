import streamlit as st
from rag_pipeline import initialize_rag

st.set_page_config(page_title="Smart Document Analyzer")

st.title("📄 Smart Document Analyzer (RAG)")
st.write("Ask questions from your PDFs")

@st.cache_resource
def load_chain():
    return initialize_rag()

qa_chain = load_chain()

query = st.text_input("Ask a question:")

if query:
    with st.spinner("Thinking..."):
        result = qa_chain({"query": query})

        st.subheader("📌 Answer")
        st.write(result["result"])

        st.subheader("📚 Sources")
        for doc in result["source_documents"]:
            st.write(f"Page: {doc.metadata.get('page', 'N/A')}")
            st.write(doc.page_content[:300] + "...")
            st.divider()