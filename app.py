import streamlit as st
from rag_pipeline import build_vector_store, answer_question

st.set_page_config(
    page_title="Document Q&A Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Document Q&A Assistant")
st.write("Ask questions about your uploaded PDF documents using Retrieval-Augmented Generation (RAG).")

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    if st.button("Process Documents"):
        with st.spinner("Processing documents..."):
            try:
                st.session_state.vector_store = build_vector_store(uploaded_files)
                st.success("Documents processed successfully.")
            except Exception as exc:
                st.error(f"Could not process the documents: {exc}")

if "vector_store" in st.session_state:
    question = st.text_input("Ask a question about the uploaded documents")

    if st.button("Ask") and question.strip():
        with st.spinner("Searching the documents and generating an answer..."):
            try:
                answer, sources = answer_question(
                    question,
                    st.session_state.vector_store,
                )

                st.subheader("Answer")
                st.write(answer)

                if sources:
                    st.subheader("Sources")
                    for source in sources:
                        st.write(f"- {source}")
            except Exception as exc:
                st.error(f"Could not generate an answer: {exc}")
