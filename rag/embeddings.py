"""
Embeddings Module
=================

This module converts text into numerical vectors (embeddings) using LM Studio.

What are Embeddings?
-------------------
Embeddings are dense vector representations of text where:
- Similar meanings → Similar vectors (close in vector space)
- Different meanings → Different vectors (far apart in vector space)

For example:
- "cat" and "kitten" would have similar embeddings
- "cat" and "database" would have very different embeddings

Why are Embeddings Important for RAG?
------------------------------------
Embeddings enable "semantic search":
1. Convert your documents to embeddings
2. Convert the user's question to an embedding
3. Find document embeddings that are "close" to the question embedding
4. Those documents are semantically related, even without keyword matches!

Example:
- Question: "What's the company vacation policy?"
- Document: "Employees receive 15 days of paid time off annually"
- These would match via embeddings even though they share no keywords!

LM Studio Integration:
---------------------
LM Studio provides an OpenAI-compatible API endpoint. This means we can use
the standard OpenAI Python library to connect to LM Studio's local server.

The default endpoint is: http://localhost:1234/v1
"""

from typing import List, Optional
from dataclasses import dataclass
import openai


@dataclass
class EmbeddingResult:
    """
    Result of an embedding operation.
    
    Attributes:
        text: The original text that was embedded
        embedding: The numerical vector representation
        model: The model used to create the embedding
        dimensions: The size of the embedding vector
    """
    text: str
    embedding: List[float]
    model: str
    dimensions: int
    
    def preview(self, num_values: int = 5) -> str:
        """Show a preview of the embedding values."""
        preview_vals = self.embedding[:num_values]
        formatted = [f"{v:.4f}" for v in preview_vals]
        return f"[{', '.join(formatted)}, ... ({self.dimensions} dimensions total)]"


class EmbeddingClient:
    """
    Client for generating embeddings using LM Studio's API.
    
    LM Studio exposes an OpenAI-compatible API, so we can use the
    standard OpenAI Python library to communicate with it.
    
    Example usage:
        client = EmbeddingClient()
        result = client.get_embedding("Hello, world!")
        print(result.embedding)  # [0.123, -0.456, ...]
    """
    
    def __init__(
        self, 
        base_url: str = "http://localhost:1234/v1",
        model: str = "text-embedding-nomic-embed-text-v1.5"
    ):
        """
        Initialize the embedding client.
        
        Args:
            base_url: The LM Studio server URL (default: localhost:1234)
            model: The embedding model name (LM Studio will use whatever is loaded)
        
        Note: LM Studio typically ignores the model parameter and uses
        whatever embedding model you have loaded in the UI.
        """
        self.base_url = base_url
        self.model = model
        
        # Create OpenAI client pointing to LM Studio
        self.client = openai.OpenAI(
            base_url=base_url,
            api_key="lm-studio"  # LM Studio doesn't require a real API key
        )
    
    def test_connection(self) -> bool:
        """
        Test if we can connect to LM Studio.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            # Try to get a simple embedding
            self.client.embeddings.create(
                input="test",
                model=self.model
            )
            return True
        except Exception:
            return False
    
    def get_embedding(self, text: str) -> EmbeddingResult:
        """
        Get the embedding vector for a single text.
        
        How it works:
        1. Send the text to LM Studio's embedding endpoint
        2. The embedding model processes the text
        3. Returns a fixed-size vector (e.g., 768 or 1536 dimensions)
        
        Args:
            text: The text to embed
            
        Returns:
            EmbeddingResult with the vector and metadata
        """
        response = self.client.embeddings.create(
            input=text,
            model=self.model
        )
        
        embedding = response.data[0].embedding
        
        return EmbeddingResult(
            text=text,
            embedding=embedding,
            model=response.model,
            dimensions=len(embedding)
        )
    
    def get_embeddings(self, texts: List[str]) -> List[EmbeddingResult]:
        """
        Get embeddings for multiple texts in a batch.
        
        Batching is more efficient than calling get_embedding() in a loop
        because it reduces network overhead.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of EmbeddingResult objects (same order as input)
        """
        if not texts:
            return []
        
        response = self.client.embeddings.create(
            input=texts,
            model=self.model
        )
        
        results = []
        for i, data in enumerate(response.data):
            results.append(EmbeddingResult(
                text=texts[i],
                embedding=data.embedding,
                model=response.model,
                dimensions=len(data.embedding)
            ))
        
        return results
    
    def get_embeddings_with_progress(
        self, 
        texts: List[str],
        batch_size: int = 10,
        progress_callback=None
    ) -> List[EmbeddingResult]:
        """
        Get embeddings with progress updates (useful for UI).
        
        Processes texts in batches and calls the progress_callback
        after each batch.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts per batch
            progress_callback: Function called with (completed, total) after each batch
            
        Returns:
            List of EmbeddingResult objects
        """
        if not texts:
            return []
        
        all_results = []
        total = len(texts)
        
        for i in range(0, total, batch_size):
            batch = texts[i:i + batch_size]
            batch_results = self.get_embeddings(batch)
            all_results.extend(batch_results)
            
            if progress_callback:
                completed = min(i + batch_size, total)
                progress_callback(completed, total)
        
        return all_results


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate cosine similarity between two vectors.
    
    Cosine similarity measures the angle between two vectors:
    - 1.0 = identical direction (very similar)
    - 0.0 = perpendicular (unrelated)
    - -1.0 = opposite direction (very different)
    
    For text embeddings, values typically range from 0.5 to 1.0
    because text embeddings are usually in a similar "quadrant".
    
    How it works:
    1. Calculate dot product: sum of (a[i] * b[i])
    2. Calculate magnitudes: sqrt(sum of squares) for each vector
    3. Divide dot product by (magnitude_a * magnitude_b)
    
    Args:
        vec1: First embedding vector
        vec2: Second embedding vector
        
    Returns:
        Similarity score between -1 and 1
    """
    import math
    
    # Calculate dot product
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    
    # Calculate magnitudes
    magnitude1 = math.sqrt(sum(a * a for a in vec1))
    magnitude2 = math.sqrt(sum(b * b for b in vec2))
    
    # Avoid division by zero
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    
    return dot_product / (magnitude1 * magnitude2)


def explain_embedding(result: EmbeddingResult) -> str:
    """
    Create an educational explanation of an embedding.
    
    Args:
        result: The embedding result to explain
        
    Returns:
        Human-readable explanation
    """
    return f"""
Embedding Explanation
====================
Original Text: "{result.text[:100]}{'...' if len(result.text) > 100 else ''}"

What happened:
1. The text was sent to the embedding model ({result.model})
2. The model converted it to a {result.dimensions}-dimensional vector
3. This vector captures the semantic meaning of the text

Vector Preview: {result.preview()}

Think of it like coordinates in a {result.dimensions}-dimensional space.
Texts with similar meanings will have nearby "coordinates".
"""
