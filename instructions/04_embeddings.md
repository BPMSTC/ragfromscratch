# Step 3: Embeddings

## What Happens in This Step?

Embeddings convert text into numerical vectors that capture meaning.

```mermaid
flowchart LR
    A["🔤 Text:<br/>'The cat sat on the mat'"] --> B[🧮 Embedding Model]
    B --> C["📊 Vector:<br/>[0.12, -0.45, 0.78, ...]<br/>(768 dimensions)"]
```

## What Are Embeddings?

An embedding is a list of numbers (a vector) that represents the "meaning" of text:

```python
# Example embedding (simplified - real ones have 768+ dimensions)
"cat" → [0.82, 0.15, -0.34, 0.67, ...]
"kitten" → [0.79, 0.18, -0.31, 0.65, ...]  # Similar to "cat"!
"database" → [-0.45, 0.92, 0.11, -0.28, ...]  # Very different
```

## Why Do Embeddings Matter?

### The Magic: Similar Meanings → Similar Vectors

```mermaid
graph TD
    subgraph Vector Space - 2D Simplified
        A["cat 🐱"]
        B["kitten 🐈"]
        C["puppy 🐕"]
        D["dog 🐶"]
        E["computer 💻"]
        F["laptop 🖥️"]
    end
    
    A --- B
    C --- D
    A --- C
    E --- F
```

In reality, this happens in 768+ dimensions, but the principle is the same!

### This Enables Semantic Search

```mermaid
flowchart TD
    Q["Question: 'What's the PTO policy?'"]
    Q --> E1["Embed → [0.23, 0.45, ...]"]
    
    subgraph docs [Document Chunks]
        D1["'Vacation days are 15 per year'<br/>[0.25, 0.43, ...] ✅ Similar!"]
        D2["'Our office is in NYC'<br/>[-0.12, 0.78, ...] ❌ Different"]
        D3["'Time off requests need approval'<br/>[0.21, 0.48, ...] ✅ Similar!"]
    end
    
    E1 --> D1
    E1 --> D2
    E1 --> D3
```

Notice: "PTO" matches "Vacation" and "Time off" even though they're different words!

## How Embedding Models Work

### The Training Process

Embedding models learn from massive amounts of text:

```mermaid
flowchart TD
    A[Billions of text examples] --> B[Neural Network Training]
    B --> C[Model learns:<br/>Words in similar contexts<br/>should have similar vectors]
    C --> D[Trained Embedding Model]
```

### What the Model Learned

The model discovers relationships like:
- "king" - "man" + "woman" ≈ "queen"
- "Paris" is to "France" as "Tokyo" is to "Japan"
- "happy", "joyful", "pleased" cluster together

## Embedding Dimensions

Real embeddings have many dimensions:

| Model | Dimensions | Quality | Speed |
|-------|------------|---------|-------|
| Small models | 384 | Good | Fast |
| Medium models | 768 | Better | Medium |
| Large models | 1536 | Best | Slower |

More dimensions = more nuance captured, but slower and more storage.

## Visualizing High Dimensions

We can't visualize 768 dimensions, but here's the concept in 3D:

```mermaid
graph TD
    subgraph 3D Vector Space
        direction TB
        A["Animals cluster together"]
        B["Technology clusters together"]
        C["Food clusters together"]
    end
```

Each cluster represents a "region" of meaning in the vector space.

## The Embedding Process in RAG

```mermaid
sequenceDiagram
    participant Chunk as Text Chunk
    participant Client as Embedding Client
    participant LM as LM Studio
    participant Result as Embedding Result
    
    Chunk->>Client: "Employees get 15 days PTO"
    Client->>LM: API Request
    Note over LM: Neural network<br/>processes text
    LM->>Client: [0.12, -0.34, 0.56, ...]
    Client->>Result: Store with metadata
    
    Note over Result: Ready for<br/>similarity search!
```

## Cosine Similarity

We measure how similar two vectors are using **cosine similarity**:

```mermaid
graph LR
    subgraph Angle Between Vectors
        A["Vector A"] --> C((Origin))
        B["Vector B"] --> C
    end
```

| Cosine Similarity | Meaning |
|-------------------|---------|
| 1.0 | Identical direction (same meaning) |
| 0.8-0.9 | Very similar |
| 0.6-0.8 | Somewhat similar |
| 0.0 | Unrelated (perpendicular) |
| -1.0 | Opposite meaning |

### The Math (Simplified)

```
similarity = (A · B) / (|A| × |B|)

Where:
- A · B = dot product (multiply and sum)
- |A|, |B| = vector magnitudes (lengths)
```

## Batch Processing

For efficiency, we embed multiple chunks at once:

```mermaid
flowchart LR
    subgraph input [Input]
        A[Chunk 1]
        B[Chunk 2]
        C[Chunk 3]
    end
    
    subgraph process [Batch API Call]
        D[Embedding Model]
    end
    
    subgraph output [Output]
        E[Vector 1]
        F[Vector 2]
        G[Vector 3]
    end
    
    A --> D
    B --> D
    C --> D
    D --> E
    D --> F
    D --> G
```

One API call is faster than three separate calls!

## LM Studio Integration

We use LM Studio's OpenAI-compatible API:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio"  # Not actually checked
)

response = client.embeddings.create(
    input="Your text here",
    model="text-embedding-nomic-embed-text-v1.5"
)

embedding = response.data[0].embedding
# Returns: [0.123, -0.456, 0.789, ...]
```

## Experiment: Embedding Similarity

Try these in the demo:

1. Upload a document about "vacation policies"
2. Ask: "What's the PTO policy?" → Should find vacation content
3. Ask: "Tell me about time off" → Should find same content
4. Ask: "What color is the sky?" → Should find nothing relevant

## Common Embedding Models

| Model | Provider | Best For |
|-------|----------|----------|
| nomic-embed-text | Nomic AI | General purpose, runs locally |
| all-MiniLM-L6 | Sentence Transformers | Fast, lightweight |
| text-embedding-ada-002 | OpenAI | High quality (paid API) |
| bge-large | BAAI | Multilingual support |

## Key Takeaways

1. **Embeddings capture meaning**, not just words
2. **Similar meanings = nearby vectors** in high-dimensional space
3. **Cosine similarity** measures how related two texts are
4. **Batch processing** is more efficient than one-at-a-time

## Next Step

Now we need somewhere to store and search these embeddings → [Vector Store](05_vector_store.md)
