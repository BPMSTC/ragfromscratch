"""
Document Loader Module
======================

This module handles loading documents from various file formats.
In a RAG system, the first step is always to get your data into text form
that can be processed and searched.

Supported formats:
- Plain text (.txt)
- PDF files (.pdf)

Educational Notes:
-----------------
Document loading seems simple, but there are important considerations:

1. **Encoding**: Text files can use different encodings (UTF-8, Latin-1, etc.)
   We try UTF-8 first, then fall back to other encodings.

2. **PDF Complexity**: PDFs can contain images, tables, multi-column layouts.
   Simple text extraction may lose structure. For production, consider
   specialized tools for complex PDFs.

3. **Metadata**: We preserve the source filename so we can show users
   where information came from (important for trust and verification).
"""

import os
from pathlib import Path
from typing import Optional
from dataclasses import dataclass


@dataclass
class Document:
    """
    A loaded document with its content and metadata.
    
    Attributes:
        content: The full text content of the document
        source: The filename or path where this document came from
        metadata: Optional additional information about the document
    """
    content: str
    source: str
    metadata: Optional[dict] = None


def load_text_file(file_path: str) -> Document:
    """
    Load a plain text file (.txt).
    
    How it works:
    1. Try to read the file as UTF-8 (most common encoding)
    2. If that fails, try Latin-1 (handles most Western characters)
    3. Return the text content with source metadata
    
    Args:
        file_path: Path to the .txt file
        
    Returns:
        Document object containing the text and source info
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file cannot be decoded
    """
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # Try different encodings
    encodings_to_try = ['utf-8', 'latin-1', 'cp1252']
    
    for encoding in encodings_to_try:
        try:
            content = path.read_text(encoding=encoding)
            return Document(
                content=content,
                source=path.name,
                metadata={
                    "file_path": str(path.absolute()),
                    "file_type": "txt",
                    "encoding": encoding,
                    "size_bytes": path.stat().st_size
                }
            )
        except UnicodeDecodeError:
            continue
    
    raise ValueError(f"Could not decode file with any known encoding: {file_path}")


def load_text_from_bytes(file_bytes: bytes, filename: str) -> Document:
    """
    Load text from raw bytes (useful for uploaded files in Streamlit).
    
    Args:
        file_bytes: The raw bytes of the text file
        filename: The original filename
        
    Returns:
        Document object containing the text and source info
    """
    encodings_to_try = ['utf-8', 'latin-1', 'cp1252']
    
    for encoding in encodings_to_try:
        try:
            content = file_bytes.decode(encoding)
            return Document(
                content=content,
                source=filename,
                metadata={
                    "file_type": "txt",
                    "encoding": encoding,
                    "size_bytes": len(file_bytes)
                }
            )
        except UnicodeDecodeError:
            continue
    
    raise ValueError(f"Could not decode file with any known encoding: {filename}")


def load_pdf_file(file_path: str) -> Document:
    """
    Load a PDF file and extract its text content.
    
    How it works:
    1. Open the PDF using PyMuPDF (also known as 'fitz')
    2. Iterate through each page
    3. Extract text from each page
    4. Combine all pages with page markers
    
    Educational Note:
    ----------------
    PDF text extraction can be tricky because:
    - PDFs store visual layout, not logical reading order
    - Tables may not extract cleanly
    - Some PDFs are scanned images (would need OCR)
    
    PyMuPDF handles most common cases well, but complex
    documents may need specialized processing.
    
    Args:
        file_path: Path to the .pdf file
        
    Returns:
        Document object containing extracted text and metadata
    """
    import fitz  # PyMuPDF
    
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    doc = fitz.open(file_path)
    
    # Extract text from all pages
    pages_text = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():  # Only include non-empty pages
            pages_text.append(f"[Page {page_num}]\n{text}")
    
    content = "\n\n".join(pages_text)
    
    return Document(
        content=content,
        source=path.name,
        metadata={
            "file_path": str(path.absolute()),
            "file_type": "pdf",
            "num_pages": len(doc),
            "size_bytes": path.stat().st_size
        }
    )


def load_pdf_from_bytes(file_bytes: bytes, filename: str) -> Document:
    """
    Load a PDF from raw bytes (useful for uploaded files in Streamlit).
    
    Args:
        file_bytes: The raw bytes of the PDF file
        filename: The original filename
        
    Returns:
        Document object containing extracted text and metadata
    """
    import fitz  # PyMuPDF
    
    # Open PDF from bytes
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    
    # Extract text from all pages
    pages_text = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():
            pages_text.append(f"[Page {page_num}]\n{text}")
    
    content = "\n\n".join(pages_text)
    
    return Document(
        content=content,
        source=filename,
        metadata={
            "file_type": "pdf",
            "num_pages": len(doc),
            "size_bytes": len(file_bytes)
        }
    )


def load_document(file_path: str) -> Document:
    """
    Automatically detect file type and load the document.
    
    This is the main entry point for loading documents.
    It looks at the file extension to determine how to process it.
    
    Supported extensions:
    - .txt → Plain text loader
    - .pdf → PDF extractor
    
    Args:
        file_path: Path to the document file
        
    Returns:
        Document object with content and metadata
        
    Raises:
        ValueError: If file type is not supported
    """
    path = Path(file_path)
    extension = path.suffix.lower()
    
    if extension == '.txt':
        return load_text_file(file_path)
    elif extension == '.pdf':
        return load_pdf_file(file_path)
    else:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            f"Supported types: .txt, .pdf"
        )


def load_document_from_bytes(file_bytes: bytes, filename: str) -> Document:
    """
    Load a document from raw bytes, auto-detecting the file type.
    
    Useful for handling file uploads in web applications like Streamlit.
    
    Args:
        file_bytes: The raw bytes of the file
        filename: The original filename (used to detect type)
        
    Returns:
        Document object with content and metadata
    """
    extension = Path(filename).suffix.lower()
    
    if extension == '.txt':
        return load_text_from_bytes(file_bytes, filename)
    elif extension == '.pdf':
        return load_pdf_from_bytes(file_bytes, filename)
    else:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            f"Supported types: .txt, .pdf"
        )
