# RAG Educational Materials

This folder contains step-by-step instructional materials explaining how RAG (Retrieval-Augmented Generation) works.

## Reading Order

1. **[01_overview.md](01_overview.md)** - The big picture: what RAG is and why it matters
2. **[02_document_loading.md](02_document_loading.md)** - Step 1: Getting text from files
3. **[03_chunking.md](03_chunking.md)** - Step 2: Splitting text into searchable pieces
4. **[04_embeddings.md](04_embeddings.md)** - Step 3: Converting text to vectors
5. **[05_vector_store.md](05_vector_store.md)** - Step 4: Storing and searching embeddings
6. **[06_pipeline.md](06_pipeline.md)** - Step 5: Putting it all together

## Using These Materials

### For Self-Study

Read through each document in order. Each one builds on the previous.

### For Teaching

Each document includes:
- **Mermaid diagrams** - Visual explanations you can project
- **Code examples** - Hands-on demonstrations
- **Experiments** - Things students can try in the demo app

### Viewing Diagrams

The Mermaid diagrams render automatically in:
- GitHub/GitLab
- VS Code with Mermaid extension
- Many Markdown viewers

Or paste them into https://mermaid.live to view.

## Quick Reference

### The RAG Pipeline

```
INGESTION:  Document → Chunks → Embeddings → Vector Store
QUERY:      Question → Embed → Search → Context → LLM → Answer
```

### Key Concepts

| Concept | One-Line Explanation |
|---------|---------------------|
| Chunking | Splitting documents into searchable pieces |
| Embedding | Converting text to numerical vectors |
| Vector Store | Database for fast similarity search |
| Similarity Search | Finding relevant chunks by meaning |
| Context | Retrieved chunks provided to the LLM |
| RAG | Combining retrieval with generation |

## Companion Demo App

Run the Streamlit app to see these concepts in action:

```bash
streamlit run app.py
```

The app's "Learn About RAG" tab provides an interactive version of these materials.
