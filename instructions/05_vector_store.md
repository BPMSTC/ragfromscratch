# Step 4: Vector Store

## What Happens in This Step?

The vector store saves embeddings and enables fast similarity search.

```mermaid
flowchart LR
    subgraph storage [Vector Store]
        A[(Embeddings)]
        B[(Text Chunks)]
        C[(Metadata)]
        D[Search Index]
    end
    
    E[New Embedding] --> A
    F[Query Vector] --> D
    D --> G[Similar Results]
```

## Why Do We Need a Vector Store?

### Regular Databases vs Vector Databases

| Regular Database | Vector Database |
|-----------------|-----------------|
| Find exact matches | Find similar matches |
| `WHERE name = 'John'` | "Find vectors near this query vector" |
| Fast for equality | Fast for similarity |
| SQL queries | Vector distance metrics |

```mermaid
flowchart TD
    subgraph regular [Regular Database Query]
        A["SELECT * WHERE status = 'active'"]
        B["Returns exact matches only"]
    end
    
    subgraph vector [Vector Database Query]
        C["Find 5 nearest to [0.1, 0.5, ...]"]
        D["Returns closest vectors by distance"]
    end
```

## How Vector Search Works

### Step 1: Index Building (During Ingestion)

```mermaid
flowchart TD
    A[Embeddings arrive] --> B[Build spatial index]
    B --> C[Organize by proximity]
    C --> D[Ready for fast search]
```

### Step 2: Similarity Search (During Query)

```mermaid
flowchart TD
    Q[Query Vector] --> S[Search Index]
    S --> N1[Nearest 1]
    S --> N2[Nearest 2]
    S --> N3[Nearest 3]
    
    N1 --> R[Return with distances]
    N2 --> R
    N3 --> R
```

## Distance Metrics

Different ways to measure "closeness":

### Cosine Distance (What We Use)

Measures the angle between vectors:

```
distance = 1 - cosine_similarity
```

| Distance | Similarity | Interpretation |
|----------|------------|----------------|
| 0.0 | 1.0 | Identical |
| 0.1 | 0.9 | Very similar |
| 0.3 | 0.7 | Somewhat similar |
| 0.5 | 0.5 | Loosely related |
| 1.0 | 0.0 | Unrelated |

### Other Metrics

```mermaid
graph TD
    A[Distance Metrics]
    A --> B[Cosine - Best for text]
    A --> C[Euclidean - L2 distance]
    A --> D[Dot Product - Fast, unnormalized]
    A --> E[Manhattan - L1 distance]
```

For text embeddings, **cosine distance** is usually best because it focuses on direction, not magnitude.

## ChromaDB: Our Vector Store

We use ChromaDB because it's:
- **Simple**: Python-native, easy to understand
- **Persistent**: Data survives restarts
- **Local**: No external server needed
- **Free**: Open source

### ChromaDB Architecture

```mermaid
flowchart TD
    subgraph chroma [ChromaDB]
        A[Collection: rag_documents]
        B[HNSW Index]
        C[SQLite Storage]
        
        A --> B
        A --> C
    end
    
    D[Your App] --> A
```

### HNSW Index

ChromaDB uses **HNSW (Hierarchical Navigable Small World)** for fast search:

```mermaid
graph TD
    subgraph hnsw [HNSW Structure]
        L2[Layer 2 - Few nodes, long jumps]
        L1[Layer 1 - More nodes, medium jumps]
        L0[Layer 0 - All nodes, short jumps]
        
        L2 --> L1
        L1 --> L0
    end
```

Search starts at top layer, then drills down for precision.

## What We Store

For each chunk, we store:

```python
{
    "id": "document.pdf_0",      # Unique identifier
    "embedding": [0.1, 0.2, ...], # The vector (768 dims)
    "document": "The actual text content...",
    "metadata": {
        "source": "document.pdf",
        "chunk_index": 0,
        "start_char": 0,
        "end_char": 500
    }
}
```

## The Search Process

```mermaid
sequenceDiagram
    participant App as Your App
    participant Chroma as ChromaDB
    participant Index as HNSW Index
    
    App->>Chroma: search(query_vector, k=3)
    Chroma->>Index: Find 3 nearest neighbors
    
    Note over Index: Navigate HNSW layers<br/>Compare distances<br/>Track best candidates
    
    Index->>Chroma: 3 closest vectors + distances
    Chroma->>App: Results with text & metadata
```

## Search Results

A search returns:

```python
[
    SearchResult(
        text="Employees receive 15 days PTO...",
        source="policies.pdf",
        chunk_index=5,
        distance=0.15,
        similarity=0.85  # (1 - distance)
    ),
    SearchResult(
        text="Time off requests require...",
        source="policies.pdf", 
        chunk_index=6,
        distance=0.22,
        similarity=0.78
    ),
    # ... more results
]
```

## Filtering with Metadata

You can filter results by metadata:

```python
# Only search in specific documents
results = store.search(
    query_embedding=vector,
    k=5,
    where={"source": "policies.pdf"}
)
```

```mermaid
flowchart LR
    A[Query] --> B[Filter by metadata]
    B --> C[Search within filtered set]
    C --> D[Results]
```

## Scaling Considerations

### Small Scale (Demo)
- In-memory or local file
- ChromaDB works great
- Thousands of chunks

### Medium Scale
- Persistent storage
- ChromaDB or Qdrant
- Millions of chunks

### Large Scale
- Distributed database
- Pinecone, Weaviate, Milvus
- Billions of chunks

```mermaid
graph LR
    A[Chunks] --> B{How many?}
    B -->|< 100K| C[ChromaDB Local]
    B -->|100K - 10M| D[ChromaDB/Qdrant]
    B -->|> 10M| E[Pinecone/Weaviate]
```

## Code Example

```python
from rag.vector_store import VectorStore

# Initialize
store = VectorStore(
    collection_name="my_docs",
    persist_directory="./my_db"
)

# Add documents
store.add_documents(
    texts=["chunk 1 text", "chunk 2 text"],
    embeddings=[[0.1, 0.2, ...], [0.3, 0.4, ...]],
    sources=["doc.pdf", "doc.pdf"],
    chunk_indices=[0, 1]
)

# Search
results = store.search(
    query_embedding=[0.15, 0.25, ...],
    k=3
)

for r in results:
    print(f"{r.source}: {r.similarity:.2%}")
```

## Persistence

ChromaDB saves data to disk:

```
./chroma_db/
├── chroma.sqlite3      # Metadata & text
├── index/              # HNSW index files
│   └── ...
```

Data persists between app restarts!

## Experiment: Search Quality

In the demo:

1. Ingest a document
2. Ask a question and see similarity scores
3. Try different `top_k` values (sidebar)
4. Watch how results change

High similarity (>0.8) = very relevant
Low similarity (<0.6) = may not be useful

## Key Takeaways

1. **Vector stores** enable fast similarity search
2. **Cosine distance** measures semantic similarity
3. **HNSW index** provides fast approximate search
4. **Metadata** allows filtering results
5. **ChromaDB** is perfect for learning and prototypes

## Next Step

Now let's put it all together in the pipeline → [RAG Pipeline](06_pipeline.md)
