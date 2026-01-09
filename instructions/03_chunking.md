# Step 2: Text Chunking

## What Happens in This Step?

Chunking splits your documents into smaller, searchable pieces.

```mermaid
flowchart LR
    A[📄 Long Document<br/>10,000 characters] --> B[✂️ Chunker]
    B --> C[Chunk 1<br/>500 chars]
    B --> D[Chunk 2<br/>500 chars]
    B --> E[Chunk 3<br/>500 chars]
    B --> F[...]
    B --> G[Chunk 20<br/>500 chars]
```

## Why Do We Need Chunking?

### Reason 1: LLM Context Limits

LLMs can only process a limited amount of text at once:

| Model | Context Window | Approx. Pages |
|-------|---------------|---------------|
| GPT-3.5 | 4,096 tokens | ~6 pages |
| GPT-4 | 8,192 tokens | ~12 pages |
| GPT-4 Turbo | 128,000 tokens | ~200 pages |
| Local LLMs | 2,048 - 8,192 | ~3-12 pages |

Even with large context windows, stuffing everything in is inefficient and expensive.

### Reason 2: Precision in Retrieval

```mermaid
flowchart TD
    subgraph bad [❌ Without Chunking]
        A[Question: What's the vacation policy?]
        B[Retrieve: Entire 50-page handbook]
        C[LLM gets flooded with irrelevant info]
    end
    
    subgraph good [✅ With Chunking]
        D[Question: What's the vacation policy?]
        E[Retrieve: 3 specific paragraphs about PTO]
        F[LLM gets focused, relevant context]
    end
```

### Reason 3: Better Embeddings

Embedding models work best on focused text:

```mermaid
graph TD
    A["Embed entire book"] --> B["Vague, generic embedding<br/>Hard to match specific queries"]
    C["Embed single paragraph"] --> D["Focused embedding<br/>Matches relevant queries precisely"]
```

## How Chunking Works

### Fixed-Size Chunking (What We Use)

```
Document: "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs."

Chunk Size: 30 characters
Overlap: 10 characters

Chunk 0: "The quick brown fox jumps over"
          ├─────────── 30 chars ───────────┤
          
Chunk 1:                     "x jumps over the lazy dog. Pac"
                             ├─────────── 30 chars ───────────┤
                             ↑
                             Overlap starts here (10 chars back)
                             
Chunk 2:                                        "y dog. Pack my box with five d"
                                                ├─────────── 30 chars ───────────┤
```

### The Overlap Explained

```mermaid
flowchart TD
    subgraph no_overlap [❌ Without Overlap]
        A["Chunk 1: ...the vacation policy is"] 
        B["Chunk 2: 15 days per year..."]
        C["Key info split across chunks!"]
    end
    
    subgraph with_overlap [✅ With Overlap]
        D["Chunk 1: ...the vacation policy is 15 days"]
        E["Chunk 2: policy is 15 days per year..."]
        F["Both chunks contain complete info"]
    end
```

## Chunking Parameters

### Chunk Size

| Size | Pros | Cons |
|------|------|------|
| Small (200-300) | Very precise matching | May lose context |
| Medium (400-600) | Good balance | Standard choice |
| Large (800-1000) | More context | Less precise matching |

### Overlap

| Overlap | When to Use |
|---------|-------------|
| 0% | Very structured docs (each section independent) |
| 10-20% | Most documents (our default) |
| 30%+ | Dense technical docs where context is critical |

## Alternative Chunking Strategies

### 1. Sentence-Based Chunking

```mermaid
flowchart LR
    A[Text] --> B[Split on periods]
    B --> C[Group sentences until size limit]
    C --> D[Complete sentences in each chunk]
```

**Pros:** Never cuts mid-sentence
**Cons:** Variable chunk sizes

### 2. Paragraph-Based Chunking

```mermaid
flowchart LR
    A[Text] --> B[Split on double newlines]
    B --> C[Each paragraph = chunk]
```

**Pros:** Natural document structure
**Cons:** Paragraphs vary wildly in size

### 3. Semantic Chunking

```mermaid
flowchart LR
    A[Text] --> B[AI analyzes topic changes]
    B --> C[Split at topic boundaries]
```

**Pros:** Most intelligent splits
**Cons:** Slow, requires AI model

## Visual: Chunk Creation Process

```mermaid
sequenceDiagram
    participant Doc as Document
    participant Chunker as Chunker
    participant Chunks as Chunk List
    
    Doc->>Chunker: "The quick brown fox..."<br/>(10,000 chars)
    
    loop Every (chunk_size - overlap) characters
        Chunker->>Chunker: Extract chunk_size chars
        Chunker->>Chunks: Add Chunk with metadata
    end
    
    Note over Chunks: Each chunk knows:<br/>- Source file<br/>- Position (start/end chars)<br/>- Chunk index
```

## The Chunk Object

```python
@dataclass
class Chunk:
    text: str           # The actual text content
    source: str         # Original document name
    chunk_index: int    # Position in document (0, 1, 2...)
    start_char: int     # Where this chunk starts
    end_char: int       # Where this chunk ends
    metadata: dict      # Additional info
```

## Experiment: Try Different Settings

In the demo sidebar, adjust:

1. **Chunk Size = 200**: See more, smaller chunks
2. **Chunk Size = 1000**: See fewer, larger chunks
3. **Overlap = 0**: No redundancy
4. **Overlap = 100**: High redundancy

Watch how it affects:
- Number of chunks created
- Content of each chunk
- Search results quality

## Common Questions

### Q: What chunk size should I use?

**A:** Start with 500 characters, then adjust based on:
- Your document type (technical = larger, conversational = smaller)
- Your questions (specific = smaller chunks, broad = larger chunks)

### Q: Can chunks be too small?

**A:** Yes! Very small chunks lose context:
- "15 days" alone doesn't explain what it refers to
- "vacation policy is 15 days per year" is much more useful

### Q: Can chunks be too large?

**A:** Yes! Very large chunks reduce precision:
- Searching returns less relevant matches
- LLM gets distracted by irrelevant content

## Next Step

Now that we have chunks, we need to convert them to searchable vectors → [Embeddings](04_embeddings.md)
