# RAG Assistant powered by Ollama

Welcome to the **Aarav's Journey** project! This repository demonstrates a Retrieval-Augmented Generation (RAG) pipeline using Python, FAISS, Sentence Transformers, and Ollama for local LLM inference. The project features a Streamlit-based chat interface that guides users through the fictional story of Aarav, allowing interactive exploration and Q&A over a knowledge base built from PDF documents.

---

## Features

- **RAG Pipeline**: Combines semantic search (FAISS) and local LLM (Ollama) for context-aware answers.
- **PDF Knowledge Base**: Ingests and indexes PDF documents about Aarav's story.
- **Streamlit Chat UI**: Minimal, modern chat interface for interactive Q&A.
- **Modular Design**: Easily extend or adapt for other onboarding, storytelling, or knowledge applications.

---

## How It Works

1. **Ingestion**: PDF files are processed and split into text chunks using `ingest.py`. Chunks are embedded with Sentence Transformers and indexed with FAISS.
2. **Retrieval**: User queries are embedded and matched to relevant chunks from the index.
3. **Generation**: Retrieved context is sent to Ollama's LLM via API, which generates a response.
4. **Chat Interface**: Users interact with the system through a Streamlit app, receiving answers and guidance about Aarav's journey.

---

## Project Structure

```
├── app.py                  # Streamlit chat interface
├── streamlit_app.py        # (Alternate entry point, if used)
├── src/
│   └── rag_ollama/
│       ├── ingest.py       # PDF ingestion, chunking, and FAISS indexing
│       ├── query.py        # Retrieval and LLM response logic
│       └── ...             # Other supporting modules
├── knowledge_base/
│   └── index/
│       ├── index.faiss     # FAISS index file
│       └── chunks.json     # Text chunks for retrieval
├── requirements.txt        # Python dependencies
├── pyproject.toml          # Project metadata
├── README.md               # This file
└── ...
```

---

## Setup & Usage

### 1. Environment Setup

```bash
# Clone the repo and enter the directory
cd rag_using_ollama

# (Recommended) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
python3 -m pip install -r requirements.txt
```

### 2. Ingest PDFs

Place your PDF files in the `knowledge_base/` directory. Then run:

```bash
python -m src.rag_ollama.ingest
```
This will create the FAISS index and chunk files in `knowledge_base/index/`.

### 3. Start the Chat App

```bash
streamlit run app.py
```
Or, if using an alternate entry point:
```bash
streamlit run streamlit_app.py
```

### 4. Ask Questions

- Use the chat box to ask about Aarav's story.
- The assistant retrieves relevant context and generates answers using the local LLM.

---

## Requirements

- Python 3.8+
- [Ollama](https://ollama.com/) (local LLM server)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)
- [Streamlit](https://streamlit.io/)
- [PyPDF2](https://pypi.org/project/PyPDF2/)

Install all dependencies via `requirements.txt`.

---

## Example Prompt

> "What challenge did Aarav face in chapter 2?"

The assistant will retrieve relevant story context and generate a focused answer.

---

## Acknowledgments

- Inspired by modern onboarding and storytelling applications.
- Built with open-source tools for local, private LLM-powered Q&A.
