"""
RAG Pipeline Module
===================

This module orchestrates the complete RAG (Retrieval-Augmented Generation) flow.

The RAG Pipeline has two main phases:

1. INGESTION PHASE (preparing your data):
   Document → Chunks → Embeddings → Vector Store
   
2. QUERY PHASE (answering questions):
   Question → Embed Question → Search Vector Store → 
   Build Prompt with Context → Generate Answer

This module ties together all the other components (document loader, chunker,
embeddings, vector store) into a cohesive pipeline with educational logging.

Educational Design:
------------------
The pipeline is designed to be "transparent" - you can see exactly what
happens at each step. This is crucial for understanding how RAG works
and for debugging issues in production systems.
"""

from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass, field
import openai

from .document_loader import Document, load_document_from_bytes
from .chunker import Chunk, chunk_text
from .embeddings import EmbeddingClient, EmbeddingResult
from .vector_store import VectorStore, SearchResult


@dataclass
class IngestionResult:
    """
    Results from ingesting a document.
    
    Contains intermediate results for educational display.
    """
    document: Document
    chunks: List[Chunk]
    embeddings: List[EmbeddingResult]
    num_chunks_stored: int
    
    def summary(self) -> str:
        """Get a summary of the ingestion."""
        return (
            f"Ingested: {self.document.source}\n"
            f"  - Original size: {len(self.document.content):,} characters\n"
            f"  - Created {len(self.chunks)} chunks\n"
            f"  - Generated {len(self.embeddings)} embeddings\n"
            f"  - Stored {self.num_chunks_stored} chunks in vector store"
        )


@dataclass
class QueryResult:
    """
    Results from a RAG query.
    
    Contains all intermediate steps for educational display.
    """
    question: str
    question_embedding: EmbeddingResult
    retrieved_chunks: List[SearchResult]
    prompt: str
    answer: str
    model_used: str
    
    def summary(self) -> str:
        """Get a summary of the query process."""
        return (
            f"Question: {self.question}\n"
            f"Retrieved {len(self.retrieved_chunks)} relevant chunks\n"
            f"Generated answer using {self.model_used}"
        )


@dataclass
class RAGPipelineConfig:
    """
    Configuration for the RAG pipeline.
    
    All parameters can be adjusted to experiment with different settings.
    """
    # LM Studio connection
    lm_studio_url: str = "http://localhost:1234/v1"
    embedding_model: str = "text-embedding-nomic-embed-text-v1.5"
    chat_model: str = "local-model"
    
    # Chunking settings
    chunk_size: int = 500
    chunk_overlap: int = 50
    
    # Retrieval settings
    top_k: int = 3  # Number of chunks to retrieve
    
    # Generation settings
    max_tokens: int = 1024
    temperature: float = 0.7
    
    # Prompt template
    system_prompt: str = """You are a helpful assistant that answers questions based on the provided context.
Use ONLY the information from the context to answer. If the context doesn't contain enough information, say so.
Be concise but thorough."""

    user_prompt_template: str = """Context:
{context}

Question: {question}

Please answer the question based on the context provided above."""


class RAGPipeline:
    """
    The main RAG pipeline that orchestrates all components.
    
    This class provides a high-level interface for:
    1. Ingesting documents (with educational intermediate results)
    2. Answering questions (with full transparency into each step)
    
    Example:
        pipeline = RAGPipeline()
        
        # Ingest a document
        result = pipeline.ingest_document(file_bytes, "document.pdf")
        print(result.summary())
        
        # Ask a question
        answer = pipeline.query("What is the main topic?")
        print(answer.answer)
    """
    
    def __init__(
        self, 
        config: Optional[RAGPipelineConfig] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            config: Pipeline configuration (uses defaults if not provided)
            progress_callback: Optional function called with (step_name, progress)
        """
        self.config = config or RAGPipelineConfig()
        self.progress_callback = progress_callback
        
        # Initialize components
        self.embedding_client = EmbeddingClient(
            base_url=self.config.lm_studio_url,
            model=self.config.embedding_model
        )
        
        self.vector_store = VectorStore()
        
        # LLM client for generation
        self.llm_client = openai.OpenAI(
            base_url=self.config.lm_studio_url,
            api_key="lm-studio"
        )
    
    def _report_progress(self, step: str, progress: float):
        """Report progress if callback is set."""
        if self.progress_callback:
            self.progress_callback(step, progress)
    
    def test_connection(self) -> Dict[str, bool]:
        """
        Test connections to LM Studio.
        
        Returns:
            Dictionary with connection status for each component
        """
        results = {"embeddings": False, "llm": False}
        
        # Test embedding connection
        try:
            self.embedding_client.get_embedding("test")
            results["embeddings"] = True
        except Exception:
            pass
        
        # Test LLM connection
        try:
            self.llm_client.chat.completions.create(
                model=self.config.chat_model,
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=5
            )
            results["llm"] = True
        except Exception:
            pass
        
        return results
    
    def ingest_document(
        self,
        file_bytes: bytes,
        filename: str
    ) -> IngestionResult:
        """
        Ingest a document into the RAG system.
        
        This is the INGESTION PHASE of RAG:
        1. Load the document (extract text from PDF/TXT)
        2. Split into chunks (manageable pieces)
        3. Generate embeddings (convert to vectors)
        4. Store in vector database (for later retrieval)
        
        Args:
            file_bytes: Raw bytes of the uploaded file
            filename: Name of the file (used to detect type)
            
        Returns:
            IngestionResult with all intermediate steps
        """
        self._report_progress("Loading document", 0.1)
        
        # Step 1: Load document
        document = load_document_from_bytes(file_bytes, filename)
        
        self._report_progress("Chunking text", 0.3)
        
        # Step 2: Chunk the document
        chunks = chunk_text(
            text=document.content,
            source=document.source,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            metadata=document.metadata
        )
        
        self._report_progress("Generating embeddings", 0.5)
        
        # Step 3: Generate embeddings for each chunk
        chunk_texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_client.get_embeddings(chunk_texts)
        
        self._report_progress("Storing in vector database", 0.8)
        
        # Step 4: Store in vector database
        num_stored = self.vector_store.add_documents(
            texts=chunk_texts,
            embeddings=[e.embedding for e in embeddings],
            sources=[chunk.source for chunk in chunks],
            chunk_indices=[chunk.chunk_index for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks]
        )
        
        self._report_progress("Complete", 1.0)
        
        return IngestionResult(
            document=document,
            chunks=chunks,
            embeddings=embeddings,
            num_chunks_stored=num_stored
        )
    
    def query(
        self,
        question: str,
        include_context: bool = True
    ) -> QueryResult:
        """
        Answer a question using RAG.
        
        This is the QUERY PHASE of RAG:
        1. Embed the question (convert to vector)
        2. Search vector store (find relevant chunks)
        3. Build prompt (combine question with context)
        4. Generate answer (using LLM)
        
        Args:
            question: The user's question
            include_context: Whether to use RAG (False = raw LLM)
            
        Returns:
            QueryResult with all intermediate steps
        """
        self._report_progress("Embedding question", 0.2)
        
        # Step 1: Embed the question
        question_embedding = self.embedding_client.get_embedding(question)
        
        # Step 2: Search for relevant chunks
        retrieved_chunks = []
        context = ""
        
        if include_context:
            self._report_progress("Searching for relevant chunks", 0.4)
            
            retrieved_chunks = self.vector_store.search(
                query_embedding=question_embedding.embedding,
                k=self.config.top_k
            )
            
            # Build context from retrieved chunks
            context_parts = []
            for i, result in enumerate(retrieved_chunks, 1):
                context_parts.append(
                    f"[Source: {result.source}, Chunk {result.chunk_index}]\n{result.text}"
                )
            context = "\n\n---\n\n".join(context_parts)
        
        self._report_progress("Building prompt", 0.6)
        
        # Step 3: Build the prompt
        if include_context and context:
            user_message = self.config.user_prompt_template.format(
                context=context,
                question=question
            )
        else:
            user_message = question
        
        messages = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        # Full prompt for display
        full_prompt = f"System: {self.config.system_prompt}\n\nUser: {user_message}"
        
        self._report_progress("Generating answer", 0.8)
        
        # Step 4: Generate answer with LLM
        response = self.llm_client.chat.completions.create(
            model=self.config.chat_model,
            messages=messages,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature
        )
        
        answer = response.choices[0].message.content
        
        self._report_progress("Complete", 1.0)
        
        return QueryResult(
            question=question,
            question_embedding=question_embedding,
            retrieved_chunks=retrieved_chunks,
            prompt=full_prompt,
            answer=answer,
            model_used=response.model
        )
    
    def compare_with_without_rag(self, question: str) -> Dict[str, QueryResult]:
        """
        Compare answers with and without RAG context.
        
        This is useful for demonstrating the value of RAG:
        - Without RAG: LLM can only use its training data
        - With RAG: LLM uses your specific documents
        
        Args:
            question: The question to ask
            
        Returns:
            Dictionary with "with_rag" and "without_rag" results
        """
        with_rag = self.query(question, include_context=True)
        without_rag = self.query(question, include_context=False)
        
        return {
            "with_rag": with_rag,
            "without_rag": without_rag
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics about the pipeline."""
        return {
            "vector_store": self.vector_store.get_stats(),
            "sources": self.vector_store.list_sources(),
            "config": {
                "chunk_size": self.config.chunk_size,
                "chunk_overlap": self.config.chunk_overlap,
                "top_k": self.config.top_k
            }
        }
    
    def clear_documents(self):
        """Clear all documents from the vector store."""
        self.vector_store.clear()
    
    def update_config(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        top_k: Optional[int] = None,
        temperature: Optional[float] = None,
        lm_studio_url: Optional[str] = None
    ):
        """
        Update pipeline configuration.
        
        Only provided values will be updated.
        """
        if chunk_size is not None:
            self.config.chunk_size = chunk_size
        if chunk_overlap is not None:
            self.config.chunk_overlap = chunk_overlap
        if top_k is not None:
            self.config.top_k = top_k
        if temperature is not None:
            self.config.temperature = temperature
        if lm_studio_url is not None:
            self.config.lm_studio_url = lm_studio_url
            # Reinitialize clients with new URL
            self.embedding_client = EmbeddingClient(
                base_url=lm_studio_url,
                model=self.config.embedding_model
            )
            self.llm_client = openai.OpenAI(
                base_url=lm_studio_url,
                api_key="lm-studio"
            )
