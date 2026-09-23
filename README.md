# RAG Knowledge Assistant

A document question-answering application built using Retrieval-Augmented Generation (RAG). The application allows users to upload PDF documents, ask questions in natural language, retrieve relevant information from the documents, and generate answers using a locally running LLM.

## Features

- Upload and process PDF documents
- Extract and split document text into smaller chunks
- Generate embeddings for document chunks
- Store embeddings using FAISS for similarity-based retrieval
- Retrieve relevant document sections for user queries
- Generate context-based answers using Ollama
- Interactive Streamlit interface for document upload and question answering
- Display relevant document sources with generated answers

## Tech Stack

- Python
- LangChain
- FAISS
- Ollama
- Streamlit
- Hugging Face Sentence Transformers
- PyPDF

## How It Works

The application follows a Retrieval-Augmented Generation pipeline:

```text
PDF Document
     |
Text Extraction
     |
Text Chunking
     |
Embedding Generation
     |
FAISS Vector Store
     |
User Question
     |
Similarity Search
     |
Relevant Document Chunks
     |
Ollama LLM
     |
Generated Answer
