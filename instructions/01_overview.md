# RAG Overview: The Big Picture

## What Problem Does RAG Solve?

Large Language Models (LLMs) are incredibly powerful, but they have limitations:

| Problem | Description | Example |
|---------|-------------|---------|
| **Knowledge Cutoff** | LLMs only know what they were trained on | Can't answer about events after training |
| **Hallucination** | LLMs can make up convincing but false information | Inventing citations that don't exist |
| **No Private Data** | LLMs don't know your documents | Can't answer about your company policies |

**RAG (Retrieval-Augmented Generation)** solves these by giving the LLM access to external knowledge at query time.

## The RAG Architecture

```mermaid
flowchart TB
    subgraph phase1 [Phase 1: Ingestion - Prepare Your Data]
        direction LR
        A[📄 Documents] --> B[✂️ Chunker]
        B --> C[🧮 Embedder]
        C --> D[(🗄️ Vector Store)]
    end
    
    subgraph phase2 [Phase 2: Query - Answer Questions]
        direction LR
        E[❓ Question] --> F[🧮 Embed Question]
        F --> G[🔍 Similarity Search]
        G --> H[📋 Retrieved Context]
        H --> I[🤖 LLM]
        I --> J[💬 Answer]
    end
    
    D --> G
    
    style phase1 fill:#e3f2fd
    style phase2 fill:#f3e5f5
```

## The Two Phases Explained

### Phase 1: Ingestion (One-time setup)

This happens **before** users ask questions. You're preparing your knowledge base.

```mermaid
sequenceDiagram
    participant Doc as Document
    participant Chunk as Chunker
    participant Embed as Embedder
    participant Store as Vector Store
    
    Doc->>Chunk: Raw text
    Note over Chunk: Split into pieces<br/>(~500 chars each)
    Chunk->>Embed: Text chunks
    Note over Embed: Convert to vectors<br/>(numbers that capture meaning)
    Embed->>Store: Vectors + text
    Note over Store: Index for fast<br/>similarity search
```

### Phase 2: Query (Every user question)

This happens **each time** a user asks a question.

```mermaid
sequenceDiagram
    participant User as User
    participant Embed as Embedder
    participant Store as Vector Store
    participant LLM as LLM
    
    User->>Embed: "What is the vacation policy?"
    Note over Embed: Convert question<br/>to vector
    Embed->>Store: Question vector
    Note over Store: Find similar<br/>document vectors
    Store->>LLM: Top 3 relevant chunks
    Note over LLM: Generate answer<br/>using context
    LLM->>User: "Employees get 15 days PTO..."
```

## Why Does This Work?

The magic is in **embeddings** - numerical representations where similar meanings are close together:

```mermaid
graph LR
    subgraph Vector Space
        A["🐱 cat"] --- B["🐈 kitten"]
        A --- C["🐕 dog"]
        D["💻 computer"] --- E["🖥️ laptop"]
        F["🏖️ vacation"] --- G["📅 time off"]
    end
```

When you search for "vacation policy", the system finds documents about "paid time off" even without exact word matches!

## Next Steps

Continue to the next sections to learn about each component in detail:

1. [Document Loading](02_document_loading.md) - Getting text from files
2. [Text Chunking](03_chunking.md) - Splitting into searchable pieces
3. [Embeddings](04_embeddings.md) - Converting text to vectors
4. [Vector Store](05_vector_store.md) - Storing and searching
5. [RAG Pipeline](06_pipeline.md) - Putting it all together
