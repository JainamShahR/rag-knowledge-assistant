from io import BytesIO
from typing import List, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.2"


def _load_uploaded_pdf(uploaded_file) -> List[Document]:
    """Load one Streamlit uploaded PDF into LangChain documents."""
    file_bytes = uploaded_file.getvalue()

    temp_path = f"/tmp/{uploaded_file.name}"

    with open(temp_path, "wb") as file:
        file.write(file_bytes)

    loader = PyPDFLoader(temp_path)
    documents = loader.load()

    for document in documents:
        document.metadata["source"] = uploaded_file.name

    return documents


def build_vector_store(uploaded_files) -> FAISS:
    """Extract, split and index uploaded PDF documents."""
    documents = []

    for uploaded_file in uploaded_files:
        documents.extend(_load_uploaded_pdf(uploaded_file))

    if not documents:
        raise ValueError("No readable PDF content was found.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    return FAISS.from_documents(chunks, embeddings)


def answer_question(
    question: str,
    vector_store: FAISS,
) -> Tuple[str, List[str]]:
    """Retrieve relevant chunks and generate an answer with Ollama."""
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return (
            "I could not find relevant information in the uploaded documents.",
            [],
        )

    context_parts = []
    sources = []

    for document in retrieved_docs:
        source = document.metadata.get("source", "Unknown document")
        page = document.metadata.get("page")

        if page is not None:
            source_text = f"{source}, page {page + 1}"
        else:
            source_text = source

        sources.append(source_text)
        context_parts.append(document.page_content)

    context = "\n\n---\n\n".join(context_parts)

    prompt = ChatPromptTemplate.from_template(
        """You answer questions using only the provided document context.

If the answer is not present in the context, say:
"I could not find this information in the uploaded documents."

Do not invent facts.

Context:
{context}

Question:
{question}

Answer:"""
    )

    llm = ChatOllama(
        model=OLLAMA_MODEL,
        temperature=0,
    )

    response = llm.invoke(
        prompt.format_messages(
            context=context,
            question=question,
        )
    )

    unique_sources = list(dict.fromkeys(sources))

    return response.content, unique_sources
