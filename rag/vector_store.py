"""
Vector Store Module
===================

This module provides persistent storage for embeddings using ChromaDB.

What is a Vector Store?
----------------------
A vector store (or vector database) is a specialized database for:
1. Storing high-dimensional vectors (embeddings)
2. Efficiently finding similar vectors (similarity search)

Unlike traditional databases that match exact values, vector stores
find the "closest" vectors to a query vector.

Why ChromaDB?
------------
ChromaDB is great for learning because:
- Simple Python API
- Runs locally (no external server needed)
- Persistent storage (survives restarts)
- Built-in embedding support (though we use our own)
- Open source and free

How Similarity Search Works:
---------------------------
1. You provide a query vector (the question's embedding)
2. ChromaDB compares it against all stored vectors
3. It returns the K most similar vectors (and their associated text)

The comparison uses a distance metric (like cosine similarity or L2 distance).
ChromaDB handles the math efficiently even with millions of vectors.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import chromadb


@dataclass
class SearchResult:
    """
    A single result from a similarity search.
    
    Attributes:
        text: The chunk text that was found
        source: The original document this came from
        chunk_index: Position of this chunk in the original document
        distance: How far this result is from the query (lower = more similar)
        similarity: Similarity score (higher = more similar, derived from distance)
        metadata: Additional stored information
    """
    text: str
    source: str
    chunk_index: int
    distance: float
    similarity: float
    metadata: Dict[str, Any]
    
    def __str__(self) -> str:
        return (
            f"[{self.source}, chunk {self.chunk_index}] "
            f"(similarity: {self.similarity:.3f})\n"
            f"{self.text[:200]}{'...' if len(self.text) > 200 else ''}"
        )


class VectorStore:
    """
    A wrapper around ChromaDB for storing and searching document embeddings.
    
    Usage:
        store = VectorStore()
        store.add_documents(chunks, embeddings)
        results = store.search(query_embedding, k=5)
    """
    
    def __init__(
        self,
        collection_name: str = "rag_documents",
        persist_directory: str = "./chroma_db"
    ):
        """
        Initialize the vector store.
        
        Args:
            collection_name: Name for this collection of documents
            persist_directory: Where to save the database on disk
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Create ChromaDB client with persistence
        # Using PersistentClient for data that survives restarts
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Get or create the collection
        # Using cosine similarity (best for text embeddings)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
    
    def add_documents(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        sources: List[str],
        chunk_indices: List[int],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> int:
        """
        Add documents to the vector store.
        
        How it works:
        1. Generate unique IDs for each document
        2. Store the text, embedding, and metadata together
        3. ChromaDB indexes the embeddings for fast search
        
        Args:
            texts: The chunk texts to store
            embeddings: The embedding vectors for each chunk
            sources: The source document for each chunk
            chunk_indices: The chunk index for each chunk
            metadatas: Optional additional metadata for each chunk
            
        Returns:
            Number of documents added
        """
        if not texts:
            return 0
        
        # Generate unique IDs
        # Using source + chunk_index ensures uniqueness
        ids = [f"{source}_{idx}" for source, idx in zip(sources, chunk_indices)]
        
        # Prepare metadata
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        # Add source and chunk_index to metadata
        for i, meta in enumerate(metadatas):
            meta["source"] = sources[i]
            meta["chunk_index"] = chunk_indices[i]
        
        # Add to ChromaDB
        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )
        
        return len(texts)
    
    def search(
        self,
        query_embedding: List[float],
        k: int = 5,
        where: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search for similar documents.
        
        How it works:
        1. Take the query embedding (your question's vector)
        2. Compare against all stored embeddings
        3. Return the k most similar results
        
        The "distance" returned is based on cosine similarity:
        - Distance closer to 0 = more similar
        - We convert to similarity (1 - distance) for easier understanding
        
        Args:
            query_embedding: The embedding vector to search for
            k: Number of results to return (default: 5)
            where: Optional filter on metadata
            
        Returns:
            List of SearchResult objects, sorted by similarity (best first)
        """
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"]
        )
        
        # Convert to SearchResult objects
        search_results = []
        
        # Results are nested in lists (because you can query multiple at once)
        if results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                distance = results["distances"][0][i]
                # Convert distance to similarity (for cosine, similarity = 1 - distance)
                similarity = 1 - distance
                
                metadata = results["metadatas"][0][i]
                
                search_results.append(SearchResult(
                    text=results["documents"][0][i],
                    source=metadata.get("source", "unknown"),
                    chunk_index=metadata.get("chunk_index", -1),
                    distance=distance,
                    similarity=similarity,
                    metadata=metadata
                ))
        
        return search_results
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with count and other stats
        """
        return {
            "collection_name": self.collection_name,
            "document_count": self.collection.count(),
            "persist_directory": self.persist_directory
        }
    
    def clear(self) -> None:
        """
        Delete all documents from the vector store.
        
        Useful for starting fresh or in demos.
        """
        # Delete and recreate the collection
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def list_sources(self) -> List[str]:
        """
        Get a list of unique source documents in the store.
        
        Returns:
            List of source document names
        """
        # Get all documents with their metadata
        results = self.collection.get(include=["metadatas"])
        
        if not results["metadatas"]:
            return []
        
        sources = set()
        for metadata in results["metadatas"]:
            if "source" in metadata:
                sources.add(metadata["source"])
        
        return sorted(list(sources))


def explain_search_results(
    query: str,
    results: List[SearchResult]
) -> str:
    """
    Create an educational explanation of search results.
    
    Args:
        query: The original question
        results: The search results
        
    Returns:
        Human-readable explanation
    """
    lines = [
        "Vector Search Results",
        "=" * 50,
        f'\nQuery: "{query}"',
        f"\nFound {len(results)} relevant chunks:\n"
    ]
    
    for i, result in enumerate(results, 1):
        lines.append(f"Result {i}:")
        lines.append(f"  Source: {result.source} (chunk {result.chunk_index})")
        lines.append(f"  Similarity: {result.similarity:.3f} ({result.similarity*100:.1f}%)")
        lines.append(f"  Text preview: {result.text[:150]}...")
        lines.append("")
    
    lines.append("\nHow to interpret similarity scores:")
    lines.append("  0.90+ : Very similar (excellent match)")
    lines.append("  0.80-0.90: Similar (good match)")
    lines.append("  0.70-0.80: Somewhat similar (may be relevant)")
    lines.append("  <0.70: Less similar (might not be relevant)")
    
    return "\n".join(lines)
