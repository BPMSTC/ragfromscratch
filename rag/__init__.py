"""
RAG From Scratch - Educational RAG Pipeline

This package demonstrates the core components of a 
Retrieval-Augmented Generation (RAG) system:

1. Document Loading - Load text and PDF files
2. Text Chunking - Split documents into searchable pieces
3. Embeddings - Convert text to semantic vectors
4. Vector Store - Store and search embeddings
5. Pipeline - Orchestrate the full RAG flow
"""

from .document_loader import load_document, load_text_file, load_pdf_file
from .chunker import chunk_text, Chunk
from .embeddings import EmbeddingClient
from .vector_store import VectorStore
from .pipeline import RAGPipeline

__all__ = [
    "load_document",
    "load_text_file", 
    "load_pdf_file",
    "chunk_text",
    "Chunk",
    "EmbeddingClient",
    "VectorStore",
    "RAGPipeline",
]
