# Step 1: Document Loading

## What Happens in This Step?

Document loading is the first step in the RAG pipeline. We need to extract raw text from various file formats.

```mermaid
flowchart LR
    subgraph inputs [Input Files]
        A[📄 .txt files]
        B[📕 .pdf files]
    end
    
    subgraph loader [Document Loader]
        C[Text Extractor]
    end
    
    subgraph output [Output]
        D[Raw Text + Metadata]
    end
    
    A --> C
    B --> C
    C --> D
```

## Why Is This Step Important?

Different file formats store text differently:

| Format | How Text is Stored | Extraction Complexity |
|--------|-------------------|----------------------|
| `.txt` | Plain text | Simple - just read the file |
| `.pdf` | Binary format with layout info | Medium - need PDF parser |
| `.docx` | XML inside a ZIP file | Medium - need docx parser |
| `.html` | Text mixed with markup | Medium - need HTML parser |

Our demo handles `.txt` and `.pdf` files.

## How Text Files Work

```python
# Text files are simple - just read and decode
content = file.read()

# But we need to handle different encodings!
# UTF-8 is most common, but older files might use Latin-1
```

### Encoding Matters!

```mermaid
flowchart TD
    A[Read File Bytes] --> B{Try UTF-8}
    B -->|Success| C[Return Text]
    B -->|Fail| D{Try Latin-1}
    D -->|Success| C
    D -->|Fail| E{Try CP1252}
    E -->|Success| C
    E -->|Fail| F[Error: Unknown Encoding]
```

## How PDF Extraction Works

PDFs are more complex because they store visual layout, not logical text flow:

```mermaid
flowchart TD
    A[PDF File] --> B[Open with PyMuPDF]
    B --> C[Iterate Pages]
    C --> D[Extract Text from Page 1]
    C --> E[Extract Text from Page 2]
    C --> F[Extract Text from Page N]
    D --> G[Combine All Text]
    E --> G
    F --> G
    G --> H[Add Page Markers]
    H --> I[Final Text Output]
```

### Example PDF Extraction

**Input:** A 3-page PDF about company policies

**Output:**
```
[Page 1]
Company Policies and Guidelines

Welcome to Acme Corp. This document outlines...

[Page 2]
Vacation Policy

Employees are entitled to 15 days of paid time off...

[Page 3]
Remote Work Policy

Our flexible work arrangement allows...
```

## The Document Object

We return a structured object with text and metadata:

```python
@dataclass
class Document:
    content: str      # The extracted text
    source: str       # Filename (for citations)
    metadata: dict    # Extra info (page count, size, etc.)
```

### Why Keep Metadata?

Metadata helps us later:
- **Source filename**: Show users where information came from
- **Page numbers**: Point to specific pages in PDFs
- **File size**: Monitor processing loads

## Common Challenges

### 1. Scanned PDFs (Images of Text)

```mermaid
flowchart LR
    A[Scanned PDF] --> B{Has Text Layer?}
    B -->|Yes| C[Extract Text]
    B -->|No| D[Need OCR]
    D --> E[Tesseract/Other OCR]
    E --> C
```

Our demo doesn't include OCR, but production systems often need it.

### 2. Complex Layouts

Tables, multi-column layouts, and sidebars can extract in wrong order:

```
Original:                    Extracted (wrong order):
┌─────────┬─────────┐       "Column 1 text Column 2 text
│ Column 1│ Column 2│        mixed together incorrectly"
│ text    │ text    │
└─────────┴─────────┘
```

### 3. Special Characters

Some PDFs use unusual fonts or encodings:
- Ligatures: "ﬁ" instead of "fi"  
- Smart quotes: """ instead of regular quotes
- Symbols: Mathematical or scientific notation

## Code Walkthrough

See `rag/document_loader.py` for the implementation:

```python
def load_document(file_path: str) -> Document:
    """
    Automatically detect file type and load the document.
    """
    extension = Path(file_path).suffix.lower()
    
    if extension == '.txt':
        return load_text_file(file_path)
    elif extension == '.pdf':
        return load_pdf_file(file_path)
    else:
        raise ValueError(f"Unsupported file type: {extension}")
```

## Try It Yourself

1. Upload different file types in the demo
2. Look at the "Document Loading" step output
3. Notice the metadata captured
4. Try files with special characters

## Next Step

Once we have raw text, we need to split it into chunks → [Text Chunking](03_chunking.md)
