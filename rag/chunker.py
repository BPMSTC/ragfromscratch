"""
Text Chunking Module
====================

This module splits documents into smaller pieces called "chunks".
Chunking is a critical step in RAG because:

1. **Context Window Limits**: LLMs can only process a limited amount of text
   at once (e.g., 4K-128K tokens). We need chunks that fit.

2. **Relevance**: Smaller chunks are more likely to be highly relevant to
   a specific question. A whole book might contain the answer, but a 
   specific paragraph is much more useful.

3. **Efficiency**: Searching smaller chunks is faster and more precise.

Chunking Strategies:
-------------------
- **Fixed size**: Split every N characters (simple but may cut mid-sentence)
- **Sentence-based**: Split on sentence boundaries
- **Paragraph-based**: Split on paragraph breaks
- **Semantic**: Use AI to find natural break points

This module uses fixed-size chunking with overlap, which is:
- Simple to understand and implement
- Works well for most use cases
- The overlap helps maintain context across chunk boundaries

Educational Note:
----------------
The "overlap" parameter is important! Without overlap, if a key piece of
information spans a chunk boundary, it might be split and neither chunk
would contain the complete information. Overlap creates redundancy that
helps ensure important context isn't lost.
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Chunk:
    """
    A piece of text from a larger document.
    
    Attributes:
        text: The actual text content of this chunk
        source: The original document this came from
        chunk_index: Position of this chunk in the document (0-indexed)
        start_char: Character position where this chunk starts in original
        end_char: Character position where this chunk ends in original
        metadata: Optional additional information
    """
    text: str
    source: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: Optional[dict] = None
    
    def __len__(self) -> int:
        """Return the length of the chunk text."""
        return len(self.text)
    
    def to_dict(self) -> dict:
        """Convert chunk to dictionary for storage."""
        return {
            "text": self.text,
            "source": self.source,
            "chunk_index": self.chunk_index,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "metadata": self.metadata or {}
        }


def chunk_text(
    text: str,
    source: str = "unknown",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    metadata: Optional[dict] = None
) -> List[Chunk]:
    """
    Split text into overlapping chunks of approximately equal size.
    
    How it works:
    1. Start at the beginning of the text
    2. Take `chunk_size` characters
    3. Move forward by `chunk_size - chunk_overlap` characters
    4. Repeat until we reach the end
    
    Visual example (chunk_size=10, overlap=3):
    
    Text: "Hello world, this is a test document"
    
    Chunk 0: "Hello worl" (chars 0-10)
    Chunk 1: "orld, this" (chars 7-17)  ← overlaps with "orl" from chunk 0
    Chunk 2: "this is a " (chars 14-24) ← overlaps with "this" from chunk 1
    ...and so on
    
    Args:
        text: The full text to chunk
        source: Name/path of the source document
        chunk_size: Target size of each chunk in characters (default: 500)
        chunk_overlap: How many characters to overlap between chunks (default: 50)
        metadata: Optional metadata to attach to each chunk
        
    Returns:
        List of Chunk objects
        
    Raises:
        ValueError: If chunk_overlap >= chunk_size
    """
    # Validate parameters
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than "
            f"chunk_size ({chunk_size})"
        )
    
    if not text or not text.strip():
        return []
    
    chunks = []
    start = 0
    chunk_index = 0
    
    # Calculate step size (how far to move forward each iteration)
    step = chunk_size - chunk_overlap
    
    while start < len(text):
        # Calculate end position for this chunk
        end = min(start + chunk_size, len(text))
        
        # Extract the chunk text
        chunk_text = text[start:end]
        
        # Only create chunk if it has meaningful content
        if chunk_text.strip():
            chunk = Chunk(
                text=chunk_text,
                source=source,
                chunk_index=chunk_index,
                start_char=start,
                end_char=end,
                metadata=metadata
            )
            chunks.append(chunk)
            chunk_index += 1
        
        # Move to next position
        start += step
        
        # Safety check: if we're at the end, break
        if end >= len(text):
            break
    
    return chunks


def chunk_text_by_sentences(
    text: str,
    source: str = "unknown",
    max_chunk_size: int = 500,
    metadata: Optional[dict] = None
) -> List[Chunk]:
    """
    Split text into chunks at sentence boundaries.
    
    This is a smarter chunking strategy that tries to keep sentences intact.
    Chunks may vary in size but won't exceed max_chunk_size.
    
    How it works:
    1. Split text into sentences (by . ! ?)
    2. Add sentences to current chunk until it would exceed max_chunk_size
    3. Start a new chunk with the next sentence
    
    Educational Note:
    ----------------
    Sentence-based chunking often produces better results because:
    - Each chunk contains complete thoughts
    - Embedding models can better understand complete sentences
    - Retrieved chunks are more readable
    
    The trade-off is that chunk sizes are less uniform.
    
    Args:
        text: The full text to chunk
        source: Name/path of the source document
        max_chunk_size: Maximum size of each chunk (default: 500)
        metadata: Optional metadata to attach to each chunk
        
    Returns:
        List of Chunk objects
    """
    import re
    
    if not text or not text.strip():
        return []
    
    # Simple sentence splitting (handles . ! ? followed by space or end)
    # This is simplified - production systems might use NLP libraries
    sentence_pattern = r'(?<=[.!?])\s+'
    sentences = re.split(sentence_pattern, text)
    
    chunks = []
    current_chunk_text = ""
    current_start = 0
    chunk_index = 0
    char_position = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        # Check if adding this sentence would exceed the limit
        test_chunk = current_chunk_text + (" " if current_chunk_text else "") + sentence
        
        if len(test_chunk) > max_chunk_size and current_chunk_text:
            # Save current chunk and start a new one
            chunk = Chunk(
                text=current_chunk_text,
                source=source,
                chunk_index=chunk_index,
                start_char=current_start,
                end_char=current_start + len(current_chunk_text),
                metadata=metadata
            )
            chunks.append(chunk)
            chunk_index += 1
            
            # Start new chunk with this sentence
            current_start = char_position
            current_chunk_text = sentence
        else:
            # Add sentence to current chunk
            if current_chunk_text:
                current_chunk_text += " " + sentence
            else:
                current_chunk_text = sentence
        
        char_position += len(sentence) + 1  # +1 for space
    
    # Don't forget the last chunk!
    if current_chunk_text.strip():
        chunk = Chunk(
            text=current_chunk_text,
            source=source,
            chunk_index=chunk_index,
            start_char=current_start,
            end_char=current_start + len(current_chunk_text),
            metadata=metadata
        )
        chunks.append(chunk)
    
    return chunks


def visualize_chunks(chunks: List[Chunk], max_display_length: int = 100) -> str:
    """
    Create a visual representation of chunks for educational display.
    
    Args:
        chunks: List of chunks to visualize
        max_display_length: Maximum characters to show per chunk
        
    Returns:
        Formatted string showing chunk information
    """
    lines = [f"Total chunks: {len(chunks)}\n"]
    
    for chunk in chunks:
        # Truncate long chunks for display
        display_text = chunk.text[:max_display_length]
        if len(chunk.text) > max_display_length:
            display_text += "..."
        
        # Replace newlines for cleaner display
        display_text = display_text.replace('\n', ' ')
        
        lines.append(
            f"[Chunk {chunk.chunk_index}] "
            f"(chars {chunk.start_char}-{chunk.end_char}, "
            f"len={len(chunk.text)})\n"
            f'  "{display_text}"\n'
        )
    
    return "\n".join(lines)
