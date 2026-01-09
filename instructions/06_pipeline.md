# Step 5: The RAG Pipeline

## Putting It All Together

The RAG Pipeline orchestrates all the components we've learned about:

```mermaid
flowchart TB
    subgraph ingestion [Ingestion Pipeline]
        direction LR
        A[📄 Document] --> B[📖 Loader]
        B --> C[✂️ Chunker]
        C --> D[🧮 Embedder]
        D --> E[(🗄️ Vector Store)]
    end
    
    subgraph query [Query Pipeline]
        direction LR
        F[❓ Question] --> G[🧮 Embed]
        G --> H[🔍 Search]
        H --> I[📋 Context]
        I --> J[📝 Prompt]
        J --> K[🤖 LLM]
        K --> L[💬 Answer]
    end
    
    E --> H
```

## The Complete Data Flow

### Ingestion Flow (Detailed)

```mermaid
sequenceDiagram
    participant User
    participant Pipeline
    participant Loader
    participant Chunker
    participant Embedder
    participant VectorStore
    
    User->>Pipeline: Upload document.pdf
    
    Pipeline->>Loader: Load file
    Loader->>Pipeline: Document(text, metadata)
    Note over Pipeline: "Welcome to Acme Corp..."<br/>(10,000 characters)
    
    Pipeline->>Chunker: Split text
    Chunker->>Pipeline: List[Chunk]
    Note over Pipeline: 20 chunks of ~500 chars each
    
    Pipeline->>Embedder: Embed chunks
    Embedder->>Pipeline: List[Embedding]
    Note over Pipeline: 20 vectors of 768 dimensions
    
    Pipeline->>VectorStore: Store all
    VectorStore->>Pipeline: Success (20 stored)
    
    Pipeline->>User: IngestionResult
```

### Query Flow (Detailed)

```mermaid
sequenceDiagram
    participant User
    participant Pipeline
    participant Embedder
    participant VectorStore
    participant LLM
    
    User->>Pipeline: "What's the vacation policy?"
    
    Pipeline->>Embedder: Embed question
    Embedder->>Pipeline: Question vector
    Note over Pipeline: [0.23, 0.45, -0.12, ...]
    
    Pipeline->>VectorStore: Search(vector, k=3)
    VectorStore->>Pipeline: Top 3 chunks
    Note over Pipeline: Chunks about PTO, time off, leave
    
    Pipeline->>Pipeline: Build prompt with context
    Note over Pipeline: System prompt +<br/>Context chunks +<br/>User question
    
    Pipeline->>LLM: Generate completion
    LLM->>Pipeline: "Based on the context..."
    
    Pipeline->>User: QueryResult(answer, steps)
```

## The Prompt Template

How we combine context with the question:

```markdown
**System Prompt:**
You are a helpful assistant that answers questions based on 
the provided context. Use ONLY the information from the context 
to answer. If the context doesn't contain enough information, 
say so.

**User Prompt:**
Context:
[Source: policies.pdf, Chunk 5]
Employees are entitled to 15 days of paid time off per year.
New employees accrue PTO at a rate of 1.25 days per month.

---

[Source: policies.pdf, Chunk 6]
Time off requests should be submitted at least 2 weeks in 
advance through the HR portal.

---

[Source: policies.pdf, Chunk 12]
Unused PTO can be carried over to the next year, up to a 
maximum of 5 days.

Question: What's the vacation policy?
```

## Why This Prompt Structure Works

```mermaid
flowchart TD
    subgraph prompt [Prompt Structure]
        A[System Prompt]
        B[Context Chunks]
        C[Question]
    end
    
    A --> D[Sets behavior:<br/>Answer from context only]
    B --> E[Provides information:<br/>Relevant document excerpts]
    C --> F[Focuses response:<br/>Specific question to answer]
    
    D --> G[LLM Response]
    E --> G
    F --> G
```

## The Power of Context

### Without RAG

```
Q: What's Acme Corp's vacation policy?

A: I don't have specific information about Acme Corp's 
   vacation policy. Generally, companies offer between 
   10-20 days of PTO...
   
   [Generic answer, may be wrong!]
```

### With RAG

```
Q: What's Acme Corp's vacation policy?

A: According to the company policies, employees receive 
   15 days of paid time off per year. New employees accrue 
   PTO at 1.25 days per month. You should submit requests 
   2 weeks in advance through HR, and you can carry over 
   up to 5 unused days.
   
   [Specific, accurate answer from your documents!]
```

## Configuration Options

The pipeline is configurable:

```python
@dataclass
class RAGPipelineConfig:
    # Connection
    lm_studio_url: str = "http://localhost:1234/v1"
    
    # Chunking
    chunk_size: int = 500      # Characters per chunk
    chunk_overlap: int = 50    # Overlap between chunks
    
    # Retrieval
    top_k: int = 3             # Chunks to retrieve
    
    # Generation
    temperature: float = 0.7   # Creativity (0=focused, 1=creative)
    max_tokens: int = 1024     # Maximum response length
```

### How Settings Affect Results

```mermaid
graph TD
    subgraph chunk_settings [Chunk Settings]
        A[Small chunks] --> A1[More precise matching]
        A[Small chunks] --> A2[Less context per chunk]
        B[Large chunks] --> B1[More context per chunk]
        B[Large chunks] --> B2[Less precise matching]
    end
    
    subgraph retrieval_settings [Retrieval Settings]
        C[Low k] --> C1[Focused context]
        C[Low k] --> C2[Might miss info]
        D[High k] --> D1[More complete]
        D[High k] --> D2[More noise]
    end
    
    subgraph generation_settings [Generation Settings]
        E[Low temp] --> E1[Consistent, focused]
        F[High temp] --> F1[Creative, varied]
    end
```

## Error Handling

The pipeline handles common issues:

```mermaid
flowchart TD
    A[User Action] --> B{Check}
    
    B -->|No LM Studio| C[Show connection error]
    B -->|No documents| D[Prompt to ingest first]
    B -->|Empty results| E[Show "no relevant info found"]
    B -->|LLM error| F[Display error message]
    B -->|Success| G[Return results]
```

## The QueryResult Object

Every query returns detailed results for transparency:

```python
@dataclass
class QueryResult:
    question: str              # Original question
    question_embedding: ...    # The embedded question
    retrieved_chunks: List     # What was found
    prompt: str               # Full prompt sent to LLM
    answer: str               # LLM's response
    model_used: str           # Which model answered
```

This transparency is key for:
- **Debugging**: See why answers might be wrong
- **Trust**: Verify sources of information
- **Learning**: Understand how RAG works

## Comparison Mode

The pipeline can show answers with and without RAG:

```mermaid
flowchart LR
    Q[Question] --> A[With RAG]
    Q --> B[Without RAG]
    
    A --> C[Uses your documents]
    B --> D[Uses only training data]
    
    C --> E[Compare!]
    D --> E
```

This demonstrates the value of RAG clearly.

## Pipeline Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Initialized: Create Pipeline
    Initialized --> Connected: Test Connection
    Connected --> Ready: Connection OK
    Connected --> Error: Connection Failed
    
    Ready --> Ingesting: Upload Document
    Ingesting --> Ready: Document Stored
    
    Ready --> Querying: Ask Question
    Querying --> Ready: Answer Generated
    
    Ready --> [*]: Close App
```

## Best Practices

### 1. Start with Good Documents

```
✅ Clear, well-structured text
✅ Relevant to expected questions
✅ Up-to-date information

❌ Scanned images without OCR
❌ Heavily formatted tables
❌ Outdated content
```

### 2. Tune Your Parameters

| Goal | Chunk Size | Overlap | Top-K |
|------|-----------|---------|-------|
| Precise answers | Smaller | Higher | Lower |
| Comprehensive answers | Larger | Lower | Higher |
| Balance | 500 | 50 | 3 |

### 3. Evaluate Results

- Check if retrieved chunks are relevant
- Verify answers against source documents
- Adjust settings based on quality

## Code Architecture

```mermaid
classDiagram
    class RAGPipeline {
        +config: RAGPipelineConfig
        +embedding_client: EmbeddingClient
        +vector_store: VectorStore
        +llm_client: OpenAI
        +ingest_document()
        +query()
        +compare_with_without_rag()
    }
    
    class EmbeddingClient {
        +get_embedding()
        +get_embeddings()
    }
    
    class VectorStore {
        +add_documents()
        +search()
        +clear()
    }
    
    RAGPipeline --> EmbeddingClient
    RAGPipeline --> VectorStore
```

## Summary

The RAG Pipeline:

1. **Orchestrates** all components into a cohesive system
2. **Provides transparency** into each step
3. **Is configurable** for different use cases
4. **Handles errors** gracefully
5. **Enables comparison** of RAG vs non-RAG

## Next: Try It Yourself!

Use the demo application to:

1. ✅ Connect to LM Studio
2. ✅ Upload documents
3. ✅ Watch the ingestion process
4. ✅ Ask questions
5. ✅ Explore each RAG step
6. ✅ Compare with/without RAG
7. ✅ Experiment with settings

Understanding RAG is crucial for building modern AI applications!
