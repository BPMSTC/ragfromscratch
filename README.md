# RAG From Scratch - Educational Demo

An educational application that demonstrates how Retrieval-Augmented Generation (RAG) works, step by step. Built for teaching students the fundamentals of RAG systems.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Table of Contents

- [What is RAG?](#what-is-rag)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Complete Setup Guide](#complete-setup-guide)
- [Running the App](#running-the-app)
- [How to Use](#how-to-use)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Educational Materials](#educational-materials)

---

## What is RAG?

**RAG (Retrieval-Augmented Generation)** is a technique that enhances Large Language Models by:

1. **Retrieving** relevant information from your own documents
2. **Augmenting** the LLM's prompt with this context
3. **Generating** answers grounded in your data

This reduces hallucinations and lets LLMs answer questions about documents they weren't trained on.

---

## Features

- **Interactive Learning**: Four tabs walking through RAG concepts
- **Step-by-Step Walkthrough**: See each stage of the RAG pipeline
- **Real-time Visualization**: Watch embeddings, similarity scores, and prompt construction
- **Adjustable Parameters**: Experiment with chunk size, overlap, and retrieval count
- **Comparison Mode**: See answers with and without RAG context
- **Local LLM Support**: Uses LM Studio for free, private, local inference

---

## Prerequisites

### 1. Python 3.10 or newer

Check your Python version:
```bash
python --version
```

### 2. LM Studio (for local LLM inference)

LM Studio provides a free, local way to run LLMs without API costs.

---

## Complete Setup Guide

### Step 1: Install LM Studio

1. Download LM Studio from **https://lmstudio.ai/**
2. Install and launch the application

### Step 2: Download Required Models

You need **TWO different types of models**:

#### A) Embedding Model (converts text to vectors)

1. In LM Studio, go to the **"Discover"** tab (magnifying glass icon)
2. Search for: `nomic-embed-text`
3. Download: **`nomic-embed-text-v1.5.GGUF`** (~275 MB)

#### B) Chat Model (generates answers)

1. In the **"Discover"** tab, search for one of these:
   - `llama 3.2 3b instruct` (recommended for 8GB RAM) - ~2GB
   - `mistral 7b instruct` (recommended for 16GB RAM) - ~4GB
2. Download your chosen model

### Step 3: Start LM Studio Server

1. Go to the **"Developer"** tab in LM Studio (left sidebar, looks like `</>`)
2. At the top, select your **chat model** from the dropdown
3. Look for the option to load an **embedding model** and select `nomic-embed-text-v1.5`
4. Click **"Start Server"**
5. Verify you see: `Server running on http://localhost:1234`

**Both models must be loaded for the RAG app to work!**

### Step 4: Clone This Repository

```bash
git clone https://github.com/YOUR_USERNAME/ragfromscratch.git
cd ragfromscratch
```

### Step 5: Create Virtual Environment & Install Dependencies

#### Windows (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install streamlit openai chromadb pymupdf python-dotenv
```

#### macOS/Linux
```bash
python -m venv venv
source venv/bin/activate
pip install streamlit openai chromadb pymupdf python-dotenv
```

---

## Running the App

### Quick Start (after initial setup)

#### Windows (PowerShell)
```powershell
cd ragfromscratch
.\venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

#### macOS/Linux
```bash
cd ragfromscratch
source venv/bin/activate
python -m streamlit run app.py
```

The app opens at **http://localhost:8501**

### Before Running - Checklist

- [ ] LM Studio is open
- [ ] Chat model is loaded (e.g., `llama-3.2-3b-instruct`)
- [ ] Embedding model is loaded (e.g., `nomic-embed-text-v1.5`)
- [ ] LM Studio server is started on port 1234
- [ ] Virtual environment is activated

---

## How to Use

### Tab 1: Learn About RAG
- Understand what RAG is and why it matters
- Interactive similarity demo
- Key concepts explained (embeddings, chunking, vector stores)

### Tab 2: Step-by-Step Walkthrough
- Interactive 8-step tutorial
- Upload a document and follow each RAG stage
- See actual data at every step

### Tab 3: Ingest Documents
- Upload TXT or PDF files
- Watch chunking, embedding, and storage in action
- View statistics about your indexed documents

### Tab 4: Ask Questions
- Ask questions about your documents
- **Detailed RAG Steps** showing:
  - Question embedding with vector visualization
  - Retrieved chunks with similarity scores explained
  - Full prompt breakdown (system, context, question)
  - LLM generation with parameters
- Compare mode: See with vs. without RAG

---

## Project Structure

```
ragfromscratch/
├── app.py                    # Main Streamlit application
├── rag/
│   ├── __init__.py           # Package exports
│   ├── document_loader.py    # Load TXT and PDF files
│   ├── chunker.py            # Split text into chunks
│   ├── embeddings.py         # LM Studio embedding client
│   ├── vector_store.py       # ChromaDB vector database wrapper
│   └── pipeline.py           # RAG orchestration
├── instructions/             # Educational materials with Mermaid diagrams
│   ├── README.md             # Reading guide
│   ├── 01_overview.md        # RAG big picture
│   ├── 02_document_loading.md
│   ├── 03_chunking.md
│   ├── 04_embeddings.md
│   ├── 05_vector_store.md
│   └── 06_pipeline.md
├── data/                     # Sample documents
│   └── sample.txt            # Sample AI history document
├── chroma_db/                # Vector database storage (created on first run)
├── venv/                     # Python virtual environment (created during setup)
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **UI** | Streamlit | Interactive web interface |
| **LLM** | LM Studio | Local LLM inference (OpenAI-compatible API) |
| **Embeddings** | LM Studio + nomic-embed | Text to vector conversion |
| **Vector Store** | ChromaDB | Similarity search database |
| **PDF Parsing** | PyMuPDF | Extract text from PDFs |

---

## Troubleshooting

### "Connection refused" error
- **Cause**: LM Studio server is not running
- **Fix**: Open LM Studio → Developer tab → Start Server

### "No embedding model" or embedding errors
- **Cause**: Embedding model not loaded in LM Studio
- **Fix**: In LM Studio, ensure `nomic-embed-text-v1.5` is loaded alongside your chat model

### "No module named streamlit"
- **Cause**: Virtual environment not activated or dependencies not installed
- **Fix**: 
  ```powershell
  .\venv\Scripts\Activate.ps1  # Windows
  source venv/bin/activate      # macOS/Linux
  pip install streamlit openai chromadb pymupdf python-dotenv
  ```

### Slow responses
- **Cause**: LLM inference is CPU-bound or model is too large
- **Fix**: 
  - Use a smaller model (e.g., 3B instead of 7B)
  - Ensure GPU acceleration is enabled in LM Studio (if you have a compatible GPU)

### App shows old data after restart
- **Cause**: ChromaDB persists data
- **Fix**: Click "Clear All Documents" in the Ingest tab, or delete the `chroma_db/` folder

---

## Educational Materials

The `instructions/` folder contains detailed markdown files with Mermaid diagrams explaining each RAG component:

1. **01_overview.md** - The big picture of RAG
2. **02_document_loading.md** - How documents are loaded and parsed
3. **03_chunking.md** - Why and how we split text into chunks
4. **04_embeddings.md** - Converting text to semantic vectors
5. **05_vector_store.md** - How ChromaDB enables similarity search
6. **06_pipeline.md** - Orchestrating the complete RAG flow

---

## Model Recommendations

### For Limited Hardware (8GB RAM)
- **Chat**: `llama-3.2-3b-instruct` (~2GB)
- **Embedding**: `nomic-embed-text-v1.5` (~275MB)

### For Better Hardware (16GB+ RAM)
- **Chat**: `mistral-7b-instruct-v0.3` (~4GB)
- **Embedding**: `nomic-embed-text-v1.5` (~275MB)

### For Best Quality (24GB+ VRAM)
- **Chat**: `llama-3.1-8b-instruct` (~5GB)
- **Embedding**: `bge-large-en-v1.5` (~1.3GB)

---

## License

MIT License - Feel free to use this for educational purposes!

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
