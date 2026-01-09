"""
RAG From Scratch - Educational Demo Application
================================================

This Streamlit application demonstrates how RAG (Retrieval-Augmented Generation)
works, step by step. It's designed for educational purposes to help students
understand the key concepts.

Run with: streamlit run app.py
"""

import streamlit as st
from pathlib import Path

# Import our RAG components
from rag.pipeline import RAGPipeline, RAGPipelineConfig
from rag.document_loader import load_document_from_bytes
from rag.chunker import chunk_text
from rag.embeddings import EmbeddingClient, cosine_similarity

# Page configuration
st.set_page_config(
    page_title="RAG From Scratch",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
    }
    .chunk-box {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #4CAF50;
    }
    .dark-chunk-box {
        background-color: #262730;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #4CAF50;
    }
    .step-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 20px;
        margin: 15px 0;
        color: white;
    }
    .step-number {
        font-size: 48px;
        font-weight: bold;
        opacity: 0.3;
        float: right;
        margin-top: -10px;
    }
    .similarity-high { color: #2e7d32; font-weight: bold; }
    .similarity-medium { color: #f57c00; font-weight: bold; }
    .similarity-low { color: #c62828; font-weight: bold; }
    .info-box {
        background-color: #e3f2fd;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
    .concept-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        border: 1px solid #dee2e6;
    }
    .pipeline-step {
        background-color: #e8f5e9;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #4CAF50;
    }
    .pipeline-step-inactive {
        background-color: #f5f5f5;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #9e9e9e;
        opacity: 0.6;
    }
    .highlight-box {
        background-color: #fff3e0;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #ff9800;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    if "connection_status" not in st.session_state:
        st.session_state.connection_status = None
    if "last_ingestion" not in st.session_state:
        st.session_state.last_ingestion = None
    if "last_query" not in st.session_state:
        st.session_state.last_query = None
    if "walkthrough_step" not in st.session_state:
        st.session_state.walkthrough_step = 0
    if "walkthrough_data" not in st.session_state:
        st.session_state.walkthrough_data = {}


def create_pipeline(config: RAGPipelineConfig) -> RAGPipeline:
    """Create or update the RAG pipeline with given config."""
    return RAGPipeline(config=config)


def render_sidebar():
    """Render the sidebar with configuration options."""
    st.sidebar.title("⚙️ Configuration")
    
    st.sidebar.markdown("### LM Studio Connection")
    lm_studio_url = st.sidebar.text_input(
        "LM Studio URL",
        value="http://localhost:1234/v1",
        help="The URL where LM Studio's local server is running"
    )
    
    # Test connection button
    if st.sidebar.button("🔌 Test Connection"):
        with st.sidebar:
            with st.spinner("Testing connection..."):
                config = RAGPipelineConfig(lm_studio_url=lm_studio_url)
                pipeline = create_pipeline(config)
                status = pipeline.test_connection()
                st.session_state.connection_status = status
                st.session_state.pipeline = pipeline
    
    # Show connection status
    if st.session_state.connection_status:
        status = st.session_state.connection_status
        if status["embeddings"] and status["llm"]:
            st.sidebar.success("✅ Connected to LM Studio")
        else:
            if not status["embeddings"]:
                st.sidebar.error("❌ Embedding model not available")
            if not status["llm"]:
                st.sidebar.error("❌ Chat model not available")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Chunking Parameters")
    
    chunk_size = st.sidebar.slider(
        "Chunk Size (characters)",
        min_value=100,
        max_value=2000,
        value=500,
        step=50,
        help="How many characters per chunk. Smaller = more precise but more chunks."
    )
    
    chunk_overlap = st.sidebar.slider(
        "Chunk Overlap (characters)",
        min_value=0,
        max_value=200,
        value=50,
        step=10,
        help="How many characters overlap between chunks. Helps maintain context."
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Retrieval Parameters")
    
    top_k = st.sidebar.slider(
        "Number of Chunks to Retrieve (k)",
        min_value=1,
        max_value=10,
        value=3,
        help="How many relevant chunks to include in the context."
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Generation Parameters")
    
    temperature = st.sidebar.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="Higher = more creative, Lower = more focused."
    )
    
    # Update pipeline with new config
    config = RAGPipelineConfig(
        lm_studio_url=lm_studio_url,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        temperature=temperature
    )
    
    if st.session_state.pipeline is None:
        st.session_state.pipeline = create_pipeline(config)
    else:
        st.session_state.pipeline.update_config(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
            temperature=temperature,
            lm_studio_url=lm_studio_url
        )
    
    # Show current stats
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Current Status")
    if st.session_state.pipeline:
        stats = st.session_state.pipeline.get_stats()
        st.sidebar.metric("Documents Indexed", stats["vector_store"]["document_count"])
        if stats["sources"]:
            st.sidebar.markdown("**Sources:**")
            for source in stats["sources"]:
                st.sidebar.markdown(f"- {source}")
    
    # Link to instructions
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📖 Documentation")
    st.sidebar.markdown("See the `instructions/` folder for detailed explanations with diagrams.")


def render_learn_tab():
    """Render the 'Learn About RAG' tab with comprehensive educational content."""
    st.header("📚 Understanding RAG")
    
    # Overview section
    st.markdown("""
    ## What is RAG?
    
    **RAG (Retrieval-Augmented Generation)** combines the power of Large Language Models 
    with your own documents. Instead of relying solely on what the LLM was trained on, 
    RAG retrieves relevant information from your data and uses it to generate accurate answers.
    """)
    
    # Visual pipeline
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 🔴 The Problem Without RAG")
        st.markdown("""
        <div class="concept-card">
        <strong>LLM Limitations:</strong>
        <ul>
            <li>❌ Knowledge frozen at training time</li>
            <li>❌ Can't access your private documents</li>
            <li>❌ May hallucinate (make up facts)</li>
            <li>❌ No source citations</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 🟢 The Solution With RAG")
        st.markdown("""
        <div class="concept-card">
        <strong>RAG Benefits:</strong>
        <ul>
            <li>✅ Access up-to-date information</li>
            <li>✅ Answer questions about YOUR data</li>
            <li>✅ Grounded in real sources</li>
            <li>✅ Can cite where info came from</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # The Two Phases
    st.markdown("## The RAG Pipeline: Two Phases")
    
    phase1, phase2 = st.columns(2)
    
    with phase1:
        st.markdown("### 📥 Phase 1: Ingestion")
        st.markdown("*Prepare your documents for searching*")
        
        steps = [
            ("1️⃣", "Load Document", "Extract text from PDF/TXT files"),
            ("2️⃣", "Chunk Text", "Split into smaller pieces (~500 chars)"),
            ("3️⃣", "Embed Chunks", "Convert text → numerical vectors"),
            ("4️⃣", "Store Vectors", "Save in vector database"),
        ]
        
        for emoji, title, desc in steps:
            st.markdown(f"""
            <div class="pipeline-step">
                <strong>{emoji} {title}</strong><br/>
                <small>{desc}</small>
            </div>
            """, unsafe_allow_html=True)
    
    with phase2:
        st.markdown("### 🔍 Phase 2: Query")
        st.markdown("*Answer questions using your documents*")
        
        steps = [
            ("1️⃣", "Embed Question", "Convert question → vector"),
            ("2️⃣", "Search Similar", "Find matching document chunks"),
            ("3️⃣", "Build Context", "Combine question + relevant chunks"),
            ("4️⃣", "Generate Answer", "LLM answers using context"),
        ]
        
        for emoji, title, desc in steps:
            st.markdown(f"""
            <div class="pipeline-step">
                <strong>{emoji} {title}</strong><br/>
                <small>{desc}</small>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Key Concepts Deep Dive
    st.markdown("## 🎓 Key Concepts Explained")
    
    concept1, concept2, concept3 = st.columns(3)
    
    with concept1:
        with st.expander("🧮 Embeddings", expanded=True):
            st.markdown("""
            **What:** Numbers that represent meaning
            
            **How:** Neural networks convert text to vectors
            
            **Why it matters:**
            - "cat" and "kitten" → similar vectors
            - "cat" and "database" → different vectors
            
            This enables **semantic search** - finding by meaning, not just keywords!
            
            **Example:**
            ```
            "vacation" → [0.2, 0.8, -0.1, ...]
            "time off" → [0.3, 0.7, -0.2, ...]
            ↑ Similar vectors despite different words!
            ```
            """)
    
    with concept2:
        with st.expander("✂️ Chunking", expanded=True):
            st.markdown("""
            **What:** Splitting documents into pieces
            
            **Why chunk?**
            - LLMs have context limits
            - Smaller = more precise search
            - Better embedding quality
            
            **Overlap matters:**
            ```
            Chunk 1: "...policy is 15 days"
            Chunk 2: "is 15 days per year..."
            ↑ Overlap preserves context!
            ```
            
            **Typical settings:**
            - Size: 300-1000 characters
            - Overlap: 10-20% of size
            """)
    
    with concept3:
        with st.expander("🔍 Similarity Search", expanded=True):
            st.markdown("""
            **What:** Finding similar vectors
            
            **How:** Cosine similarity
            - 1.0 = identical
            - 0.8+ = very similar
            - 0.6-0.8 = somewhat similar
            - <0.6 = probably not relevant
            
            **The process:**
            1. Your question → vector
            2. Compare to all stored vectors
            3. Return top K closest
            
            **It's fast!**
            Special indexes (like HNSW) enable
            searching millions of vectors quickly.
            """)
    
    st.markdown("---")
    
    # Interactive Demo
    st.markdown("## 🧪 Quick Concept Demo")
    
    st.markdown("""
    See how similarity works with a simple example. 
    These sentences will be compared using embeddings:
    """)
    
    if st.session_state.connection_status and st.session_state.connection_status.get("embeddings"):
        demo_sentences = [
            "The cat sat on the mat",
            "A kitten was resting on the rug",
            "The database server crashed",
            "I love machine learning",
        ]
        
        query = st.text_input("Enter a sentence to compare:", "The kitty is on the floor")
        
        if st.button("🔬 Compare Similarities"):
            with st.spinner("Computing embeddings..."):
                try:
                    client = st.session_state.pipeline.embedding_client
                    
                    # Get query embedding
                    query_emb = client.get_embedding(query)
                    
                    # Get embeddings for demo sentences
                    results = []
                    for sent in demo_sentences:
                        sent_emb = client.get_embedding(sent)
                        sim = cosine_similarity(query_emb.embedding, sent_emb.embedding)
                        results.append((sent, sim))
                    
                    # Sort by similarity
                    results.sort(key=lambda x: x[1], reverse=True)
                    
                    st.markdown("### Results (sorted by similarity):")
                    for sent, sim in results:
                        if sim >= 0.8:
                            color = "🟢"
                        elif sim >= 0.6:
                            color = "🟡"
                        else:
                            color = "🔴"
                        st.markdown(f"{color} **{sim:.1%}** - \"{sent}\"")
                    
                    st.info("💡 Notice how semantic similarity works - 'cat/kitten/kitty' are similar even with different words!")
                    
                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        st.warning("⚠️ Connect to LM Studio first to try this demo")


def render_walkthrough_tab():
    """Render an interactive step-by-step walkthrough."""
    st.header("🚶 Interactive Walkthrough")
    
    st.markdown("""
    Follow along step-by-step to understand exactly what happens in RAG.
    Each step shows you the actual data being processed.
    """)
    
    if not st.session_state.connection_status or not st.session_state.connection_status.get("embeddings"):
        st.warning("⚠️ Please connect to LM Studio first (use the sidebar)")
        return
    
    pipeline = st.session_state.pipeline
    
    # Progress indicator
    steps = ["Upload", "Load", "Chunk", "Embed", "Store", "Question", "Search", "Generate"]
    current_step = st.session_state.walkthrough_step
    
    # Show progress bar
    progress_cols = st.columns(len(steps))
    for i, (col, step_name) in enumerate(zip(progress_cols, steps)):
        with col:
            if i < current_step:
                st.markdown(f"✅ {step_name}")
            elif i == current_step:
                st.markdown(f"👉 **{step_name}**")
            else:
                st.markdown(f"⬜ {step_name}")
    
    st.markdown("---")
    
    # Step content
    if current_step == 0:
        render_walkthrough_upload()
    elif current_step == 1:
        render_walkthrough_load()
    elif current_step == 2:
        render_walkthrough_chunk()
    elif current_step == 3:
        render_walkthrough_embed()
    elif current_step == 4:
        render_walkthrough_store()
    elif current_step == 5:
        render_walkthrough_question()
    elif current_step == 6:
        render_walkthrough_search()
    elif current_step == 7:
        render_walkthrough_generate()
    
    # Navigation
    st.markdown("---")
    nav_cols = st.columns([1, 1, 1])
    
    with nav_cols[0]:
        if current_step > 0:
            if st.button("⬅️ Previous Step"):
                st.session_state.walkthrough_step -= 1
                st.rerun()
    
    with nav_cols[1]:
        if st.button("🔄 Reset Walkthrough"):
            st.session_state.walkthrough_step = 0
            st.session_state.walkthrough_data = {}
            st.rerun()
    
    with nav_cols[2]:
        if current_step < len(steps) - 1:
            can_proceed = check_walkthrough_can_proceed(current_step)
            if can_proceed:
                if st.button("Next Step ➡️"):
                    st.session_state.walkthrough_step += 1
                    st.rerun()


def check_walkthrough_can_proceed(step: int) -> bool:
    """Check if the user can proceed to the next step."""
    data = st.session_state.walkthrough_data
    
    if step == 0:
        return "file_bytes" in data
    elif step == 1:
        return "document" in data
    elif step == 2:
        return "chunks" in data
    elif step == 3:
        return "embeddings" in data
    elif step == 4:
        return "stored" in data
    elif step == 5:
        return "question" in data
    elif step == 6:
        return "search_results" in data
    
    return True


def render_walkthrough_upload():
    """Step 0: Upload a document."""
    st.markdown("## Step 1: Upload a Document")
    
    st.markdown("""
    <div class="highlight-box">
    <strong>🎯 Goal:</strong> Get a document into the system<br/>
    <strong>📚 What you'll learn:</strong> RAG starts with your own data - documents you want to search
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    Upload a text or PDF file. This is the document you'll be able to ask questions about.
    
    **Try it:** Upload the sample file from `data/sample.txt` or your own document.
    """)
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["txt", "pdf"],
        key="walkthrough_upload"
    )
    
    if uploaded_file:
        file_bytes = uploaded_file.read()
        st.session_state.walkthrough_data["file_bytes"] = file_bytes
        st.session_state.walkthrough_data["filename"] = uploaded_file.name
        
        st.success(f"✅ Loaded: {uploaded_file.name} ({len(file_bytes):,} bytes)")
        st.info("👉 Click 'Next Step' to continue")


def render_walkthrough_load():
    """Step 1: Load and extract text."""
    st.markdown("## Step 2: Extract Text from Document")
    
    st.markdown("""
    <div class="highlight-box">
    <strong>🎯 Goal:</strong> Extract raw text from the file<br/>
    <strong>📚 What you'll learn:</strong> Different file formats require different extraction methods
    </div>
    """, unsafe_allow_html=True)
    
    data = st.session_state.walkthrough_data
    
    if "file_bytes" not in data:
        st.warning("Please upload a file first")
        return
    
    st.markdown(f"""
    **File:** {data['filename']}
    
    Now we extract the text content. For PDFs, this means parsing the binary format.
    For text files, we handle character encoding.
    """)
    
    if st.button("📖 Extract Text"):
        with st.spinner("Extracting text..."):
            try:
                document = load_document_from_bytes(
                    data["file_bytes"], 
                    data["filename"]
                )
                st.session_state.walkthrough_data["document"] = document
                
                st.success("✅ Text extracted successfully!")
                
                col1, col2 = st.columns([1, 1])
                with col1:
                    st.metric("Characters Extracted", f"{len(document.content):,}")
                with col2:
                    st.metric("File Type", document.metadata.get("file_type", "unknown"))
                
                st.markdown("### Extracted Text Preview:")
                st.text_area(
                    "First 1000 characters:",
                    document.content[:1000] + ("..." if len(document.content) > 1000 else ""),
                    height=200
                )
                
                st.markdown("### Metadata:")
                st.json(document.metadata)
                
            except Exception as e:
                st.error(f"Error extracting text: {e}")
    
    if "document" in data:
        st.info("👉 Click 'Next Step' to continue to chunking")


def render_walkthrough_chunk():
    """Step 2: Chunk the text."""
    st.markdown("## Step 3: Split into Chunks")
    
    st.markdown("""
    <div class="highlight-box">
    <strong>🎯 Goal:</strong> Split the document into searchable pieces<br/>
    <strong>📚 What you'll learn:</strong> Why we chunk and how overlap helps
    </div>
    """, unsafe_allow_html=True)
    
    data = st.session_state.walkthrough_data
    
    if "document" not in data:
        st.warning("Please extract text first")
        return
    
    document = data["document"]
    pipeline = st.session_state.pipeline
    
    st.markdown(f"""
    **Document:** {document.source} ({len(document.content):,} characters)
    
    We'll split this into chunks of ~{pipeline.config.chunk_size} characters 
    with {pipeline.config.chunk_overlap} character overlap.
    """)
    
    # Visual explanation
    st.markdown("### Why Chunking?")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**🎯 Precision**")
        st.markdown("Small chunks = precise search matches")
    with col2:
        st.markdown("**📏 LLM Limits**")
        st.markdown("Context windows are limited")
    with col3:
        st.markdown("**🔗 Overlap**")
        st.markdown("Prevents losing info at boundaries")
    
    if st.button("✂️ Chunk Text"):
        chunks = chunk_text(
            text=document.content,
            source=document.source,
            chunk_size=pipeline.config.chunk_size,
            chunk_overlap=pipeline.config.chunk_overlap
        )
        st.session_state.walkthrough_data["chunks"] = chunks
        
        st.success(f"✅ Created {len(chunks)} chunks!")
        
        st.markdown("### Chunk Preview:")
        
        for i, chunk in enumerate(chunks[:5]):
            with st.expander(f"Chunk {i} (chars {chunk.start_char}-{chunk.end_char})", expanded=(i==0)):
                st.text(chunk.text)
                if i < len(chunks) - 1 and pipeline.config.chunk_overlap > 0:
                    next_chunk = chunks[i + 1]
                    overlap_text = chunk.text[-pipeline.config.chunk_overlap:]
                    st.markdown(f"**Overlap with next chunk:** `{overlap_text[:50]}...`")
        
        if len(chunks) > 5:
            st.info(f"... and {len(chunks) - 5} more chunks")
    
    if "chunks" in data:
        st.info("👉 Click 'Next Step' to continue to embedding")


def render_walkthrough_embed():
    """Step 3: Generate embeddings."""
    st.markdown("## Step 4: Generate Embeddings")
    
    st.markdown("""
    <div class="highlight-box">
    <strong>🎯 Goal:</strong> Convert text chunks to numerical vectors<br/>
    <strong>📚 What you'll learn:</strong> How text becomes searchable numbers
    </div>
    """, unsafe_allow_html=True)
    
    data = st.session_state.walkthrough_data
    
    if "chunks" not in data:
        st.warning("Please chunk the text first")
        return
    
    chunks = data["chunks"]
    pipeline = st.session_state.pipeline
    
    st.markdown(f"""
    **Chunks to embed:** {len(chunks)}
    
    Each chunk will be converted to a vector of numbers. 
    These vectors capture the semantic meaning of the text.
    """)
    
    # Visual explanation
    st.markdown("### What Happens:")
    st.code("""
    "Employees get 15 days PTO"
           ↓
    [0.123, -0.456, 0.789, 0.012, -0.345, ...]
    (768+ dimensions capturing meaning)
    """, language=None)
    
    if st.button("🧮 Generate Embeddings"):
        progress = st.progress(0)
        status = st.empty()
        
        embeddings = []
        for i, chunk in enumerate(chunks):
            status.text(f"Embedding chunk {i+1}/{len(chunks)}...")
            progress.progress((i + 1) / len(chunks))
            
            emb = pipeline.embedding_client.get_embedding(chunk.text)
            embeddings.append(emb)
        
        st.session_state.walkthrough_data["embeddings"] = embeddings
        
        st.success(f"✅ Generated {len(embeddings)} embeddings!")
        
        st.markdown("### Embedding Details:")
        
        first_emb = embeddings[0]
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Dimensions", first_emb.dimensions)
        with col2:
            st.metric("Model", first_emb.model)
        
        st.markdown("### First Embedding Preview:")
        st.code(first_emb.preview(20))
        
        # Show that similar chunks have similar embeddings
        if len(embeddings) >= 2:
            st.markdown("### Similarity Between Chunks:")
            sim = cosine_similarity(embeddings[0].embedding, embeddings[1].embedding)
            st.markdown(f"Chunks 0 and 1 similarity: **{sim:.1%}**")
            st.markdown("(Consecutive chunks often have higher similarity due to overlap)")
    
    if "embeddings" in data:
        st.info("👉 Click 'Next Step' to store in vector database")


def render_walkthrough_store():
    """Step 4: Store in vector database."""
    st.markdown("## Step 5: Store in Vector Database")
    
    st.markdown("""
    <div class="highlight-box">
    <strong>🎯 Goal:</strong> Save embeddings for fast similarity search<br/>
    <strong>📚 What you'll learn:</strong> How vector databases enable semantic search
    </div>
    """, unsafe_allow_html=True)
    
    data = st.session_state.walkthrough_data
    
    if "embeddings" not in data:
        st.warning("Please generate embeddings first")
        return
    
    chunks = data["chunks"]
    embeddings = data["embeddings"]
    pipeline = st.session_state.pipeline
    
    st.markdown(f"""
    **Embeddings to store:** {len(embeddings)}
    
    We'll store these in ChromaDB, a vector database that enables 
    fast similarity search across all your documents.
    """)
    
    if st.button("🗄️ Store in Database"):
        pipeline.vector_store.add_documents(
            texts=[c.text for c in chunks],
            embeddings=[e.embedding for e in embeddings],
            sources=[c.source for c in chunks],
            chunk_indices=[c.chunk_index for c in chunks]
        )
        
        st.session_state.walkthrough_data["stored"] = True
        
        stats = pipeline.get_stats()
        
        st.success("✅ Stored in vector database!")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Documents", stats["vector_store"]["document_count"])
        with col2:
            st.metric("Sources", len(stats["sources"]))
        
        st.markdown("### What's Stored:")
        st.markdown("""
        For each chunk, we store:
        - The original text (for retrieval)
        - The embedding vector (for searching)
        - Metadata (source file, chunk position)
        """)
    
    if "stored" in data:
        st.success("🎉 **Ingestion Complete!** Your document is now searchable.")
        st.info("👉 Click 'Next Step' to ask a question")


def render_walkthrough_question():
    """Step 5: Ask a question."""
    st.markdown("## Step 6: Ask a Question")
    
    st.markdown("""
    <div class="highlight-box">
    <strong>🎯 Goal:</strong> Enter a question to search your documents<br/>
    <strong>📚 What you'll learn:</strong> How questions are processed in RAG
    </div>
    """, unsafe_allow_html=True)
    
    data = st.session_state.walkthrough_data
    pipeline = st.session_state.pipeline
    
    stats = pipeline.get_stats()
    if stats["vector_store"]["document_count"] == 0:
        st.warning("Please complete the ingestion steps first")
        return
    
    st.markdown(f"""
    **Documents available:** {stats["vector_store"]["document_count"]} chunks
    
    Now ask a question! The system will find relevant chunks and generate an answer.
    """)
    
    question = st.text_input(
        "Your question:",
        value=data.get("question", ""),
        placeholder="What is RAG and why is it useful?"
    )
    
    if question:
        if st.button("❓ Process Question"):
            # Embed the question
            question_emb = pipeline.embedding_client.get_embedding(question)
            
            st.session_state.walkthrough_data["question"] = question
            st.session_state.walkthrough_data["question_embedding"] = question_emb
            
            st.success("✅ Question embedded!")
            
            st.markdown("### Question Embedding:")
            st.code(question_emb.preview(10))
            
            st.markdown("""
            The question is now a vector that can be compared against 
            all document chunk vectors to find relevant information.
            """)
    
    if "question" in data:
        st.info("👉 Click 'Next Step' to search for relevant chunks")


def render_walkthrough_search():
    """Step 6: Search for relevant chunks."""
    st.markdown("## Step 7: Search for Relevant Chunks")
    
    st.markdown("""
    <div class="highlight-box">
    <strong>🎯 Goal:</strong> Find document chunks similar to the question<br/>
    <strong>📚 What you'll learn:</strong> How similarity search works
    </div>
    """, unsafe_allow_html=True)
    
    data = st.session_state.walkthrough_data
    
    if "question_embedding" not in data:
        st.warning("Please enter and process a question first")
        return
    
    question = data["question"]
    question_emb = data["question_embedding"]
    pipeline = st.session_state.pipeline
    
    st.markdown(f"""
    **Question:** "{question}"
    
    Searching for the {pipeline.config.top_k} most similar chunks...
    """)
    
    if st.button("🔍 Search"):
        results = pipeline.vector_store.search(
            query_embedding=question_emb.embedding,
            k=pipeline.config.top_k
        )
        
        st.session_state.walkthrough_data["search_results"] = results
        
        st.success(f"✅ Found {len(results)} relevant chunks!")
        
        st.markdown("### Search Results:")
        
        for i, result in enumerate(results):
            if result.similarity >= 0.8:
                sim_color = "🟢"
                sim_label = "Excellent match"
            elif result.similarity >= 0.6:
                sim_color = "🟡"
                sim_label = "Good match"
            else:
                sim_color = "🔴"
                sim_label = "Weak match"
            
            with st.expander(f"{sim_color} Result {i+1}: {result.similarity:.1%} similarity", expanded=True):
                st.markdown(f"**Source:** {result.source} (chunk {result.chunk_index})")
                st.markdown(f"**Similarity:** {result.similarity:.1%} - {sim_label}")
                st.text_area(f"Content:", result.text, height=150, key=f"result_{i}")
    
    if "search_results" in data:
        st.info("👉 Click 'Next Step' to generate the final answer")


def render_walkthrough_generate():
    """Step 7: Generate the answer."""
    st.markdown("## Step 8: Generate Answer")
    
    st.markdown("""
    <div class="highlight-box">
    <strong>🎯 Goal:</strong> Use the LLM to generate an answer from context<br/>
    <strong>📚 What you'll learn:</strong> How RAG combines retrieval with generation
    </div>
    """, unsafe_allow_html=True)
    
    data = st.session_state.walkthrough_data
    
    if "search_results" not in data:
        st.warning("Please complete the search step first")
        return
    
    question = data["question"]
    results = data["search_results"]
    pipeline = st.session_state.pipeline
    
    st.markdown(f"**Question:** \"{question}\"")
    st.markdown(f"**Context chunks:** {len(results)}")
    
    # Build and show the prompt
    context_parts = []
    for i, result in enumerate(results):
        context_parts.append(f"[Source: {result.source}]\n{result.text}")
    context = "\n\n---\n\n".join(context_parts)
    
    prompt = pipeline.config.user_prompt_template.format(
        context=context,
        question=question
    )
    
    with st.expander("📝 View Full Prompt (sent to LLM)", expanded=False):
        st.text_area("System Prompt:", pipeline.config.system_prompt, height=100)
        st.text_area("User Prompt:", prompt, height=300)
    
    if st.button("🤖 Generate Answer"):
        with st.spinner("Generating answer..."):
            result = pipeline.query(question)
            
            st.markdown("---")
            st.markdown("## 💬 Final Answer")
            st.markdown(result.answer)
            
            st.markdown("---")
            st.success("🎉 **Walkthrough Complete!** You've seen every step of the RAG pipeline.")
            
            st.markdown("""
            ### What Just Happened:
            1. ✅ Your document was loaded and chunked
            2. ✅ Each chunk was converted to an embedding
            3. ✅ Embeddings were stored in a vector database
            4. ✅ Your question was embedded
            5. ✅ Similar chunks were retrieved
            6. ✅ The LLM generated an answer using the context
            
            **This is RAG!** The LLM's answer is grounded in your actual document.
            """)


def render_ingest_tab():
    """Render the 'Ingest Documents' tab."""
    st.header("📥 Ingest Documents")
    
    if not st.session_state.connection_status or not st.session_state.connection_status.get("embeddings"):
        st.warning("⚠️ Please connect to LM Studio first (use the sidebar)")
        return
    
    st.markdown("""
    Upload documents to make them searchable. The system will automatically:
    1. Extract text
    2. Split into chunks  
    3. Generate embeddings
    4. Store in the vector database
    """)
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["txt", "pdf"],
        help="Upload a .txt or .pdf file"
    )
    
    if uploaded_file is not None:
        st.markdown(f"**Selected file:** {uploaded_file.name} ({uploaded_file.size:,} bytes)")
        
        if st.button("🚀 Ingest Document", type="primary"):
            pipeline = st.session_state.pipeline
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def update_progress(step: str, progress: float):
                progress_bar.progress(progress)
                status_text.text(f"Step: {step}")
            
            pipeline.progress_callback = update_progress
            
            try:
                file_bytes = uploaded_file.read()
                result = pipeline.ingest_document(file_bytes, uploaded_file.name)
                st.session_state.last_ingestion = result
                
                st.success("✅ Document ingested successfully!")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Original Size", f"{len(result.document.content):,} chars")
                with col2:
                    st.metric("Chunks Created", len(result.chunks))
                with col3:
                    st.metric("Embeddings", len(result.embeddings))
                
                with st.expander("📝 View Details"):
                    st.markdown("### Chunks Created:")
                    for i, chunk in enumerate(result.chunks[:3]):
                        st.markdown(f"**Chunk {i}** (chars {chunk.start_char}-{chunk.end_char})")
                        st.text(chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text)
                    
                    if len(result.chunks) > 3:
                        st.info(f"... and {len(result.chunks) - 3} more chunks")
                        
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    st.markdown("---")
    if st.button("🗑️ Clear All Documents"):
        if st.session_state.pipeline:
            st.session_state.pipeline.clear_documents()
            st.success("Database cleared!")
            st.rerun()


def render_query_tab():
    """Render the 'Ask Questions' tab with detailed educational content."""
    st.header("❓ Ask Questions")
    
    if not st.session_state.connection_status:
        st.warning("⚠️ Please connect to LM Studio first (use the sidebar)")
        return
    
    pipeline = st.session_state.pipeline
    stats = pipeline.get_stats()
    
    if stats["vector_store"]["document_count"] == 0:
        st.warning("⚠️ No documents ingested yet. Upload documents first.")
        return
    
    st.markdown(f"**{stats['vector_store']['document_count']}** chunks from **{len(stats['sources'])}** source(s) available")
    
    question = st.text_input(
        "Your Question:",
        placeholder="What is the main topic of the documents?"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        show_steps = st.checkbox("📋 Show RAG Steps", value=True)
    with col2:
        compare_mode = st.checkbox("⚖️ Compare with/without RAG")
    
    if st.button("🔍 Ask", type="primary") and question:
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def update_progress(step: str, progress: float):
            progress_bar.progress(progress)
            status_text.text(f"Step: {step}")
        
        pipeline.progress_callback = update_progress
        
        try:
            if compare_mode:
                results = pipeline.compare_with_without_rag(question)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("### 🔍 With RAG")
                    st.markdown(results["with_rag"].answer)
                with col2:
                    st.markdown("### 🤖 Without RAG")
                    st.markdown(results["without_rag"].answer)
                
                result = results["with_rag"]
            else:
                result = pipeline.query(question)
                st.markdown("### 💬 Answer")
                st.markdown(result.answer)
            
            if show_steps:
                st.markdown("---")
                st.markdown("## 🔬 RAG Pipeline Steps - Detailed View")
                
                # ============ STEP 1: QUESTION EMBEDDING ============
                with st.expander("Step 1: Question Embedding", expanded=True):
                    st.markdown("""
                    <div class="highlight-box">
                    <strong>What's happening:</strong> Your question is converted into a numerical vector 
                    (embedding) so we can mathematically compare it against all document chunks.
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown(f"**Your Question:** \"{result.question}\"")
                    
                    # Embedding details
                    emb = result.question_embedding
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Dimensions", f"{emb.dimensions:,}")
                    with col2:
                        st.metric("Model", emb.model.split('/')[-1][:20])
                    with col3:
                        # Calculate magnitude
                        import math
                        magnitude = math.sqrt(sum(x*x for x in emb.embedding[:100]))
                        st.metric("Vector Magnitude", f"{magnitude:.2f}")
                    
                    st.markdown("**What do these numbers mean?**")
                    st.markdown("""
                    - **Dimensions**: Each number represents a different aspect of meaning (semantic features)
                    - **Values**: Typically range from -1 to 1, capturing how strongly each feature is present
                    - **Similar meanings → Similar vectors**: Questions about the same topic will have nearby vectors
                    """)
                    
                    st.markdown("**Embedding Vector Preview** (first 20 of {} dimensions):".format(emb.dimensions))
                    
                    # Show embedding as a mini visualization
                    preview_vals = emb.embedding[:20]
                    cols = st.columns(10)
                    for i, val in enumerate(preview_vals[:10]):
                        with cols[i]:
                            color = "🟢" if val > 0 else "🔴"
                            st.markdown(f"{color}<br>`{val:.3f}`", unsafe_allow_html=True)
                    
                    st.code(f"[{', '.join(f'{v:.4f}' for v in preview_vals)}...]")
                    
                    st.info("💡 **Key Insight:** This vector will be compared against every chunk's vector to find the most similar content.")
                
                # ============ STEP 2: RETRIEVED CHUNKS ============
                with st.expander("Step 2: Retrieved Chunks (Similarity Search)", expanded=True):
                    st.markdown("""
                    <div class="highlight-box">
                    <strong>What's happening:</strong> We compare your question's vector against all stored 
                    chunk vectors using <strong>cosine similarity</strong>. The most similar chunks are retrieved.
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown(f"**Searched:** {stats['vector_store']['document_count']} chunks")
                    st.markdown(f"**Retrieved:** Top {len(result.retrieved_chunks)} most similar chunks")
                    
                    # Explain similarity scores
                    st.markdown("### Understanding Similarity Scores")
                    st.markdown("""
                    | Score | Meaning | Interpretation |
                    |-------|---------|----------------|
                    | **90-100%** | 🟢 Excellent | Almost certainly relevant - very close semantic match |
                    | **70-89%** | 🟢 Good | Likely relevant - discusses similar topics |
                    | **50-69%** | 🟡 Moderate | Possibly relevant - some topical overlap |
                    | **30-49%** | 🔴 Weak | Probably not relevant - different topics |
                    | **0-29%** | 🔴 Poor | Not relevant - unrelated content |
                    """)
                    
                    st.markdown("---")
                    st.markdown("### Retrieved Chunks Ranked by Relevance")
                    
                    for i, chunk in enumerate(result.retrieved_chunks):
                        sim_pct = chunk.similarity * 100
                        distance = chunk.distance
                        
                        # Determine quality tier
                        if sim_pct >= 80:
                            color = "🟢"
                            quality = "Excellent Match"
                            bar_color = "green"
                        elif sim_pct >= 60:
                            color = "🟡"
                            quality = "Good Match"
                            bar_color = "orange"
                        else:
                            color = "🔴"
                            quality = "Weak Match"
                            bar_color = "red"
                        
                        st.markdown(f"### {color} Chunk #{i+1}: {sim_pct:.1f}% Similarity")
                        
                        # Metrics row
                        m1, m2, m3, m4 = st.columns(4)
                        with m1:
                            st.metric("Similarity", f"{sim_pct:.1f}%")
                        with m2:
                            st.metric("Distance", f"{distance:.4f}")
                        with m3:
                            st.metric("Source", chunk.source[:15])
                        with m4:
                            st.metric("Chunk #", chunk.chunk_index)
                        
                        # Visual similarity bar
                        st.progress(chunk.similarity)
                        
                        st.markdown(f"**Quality:** {quality}")
                        st.markdown(f"**Why this score?** The vector distance between your question and this chunk is **{distance:.4f}**. Lower distance = higher similarity.")
                        
                        # Show the actual text
                        st.markdown("**Chunk Content:**")
                        st.text_area(
                            f"chunk_{i}_text",
                            chunk.text,
                            height=150,
                            label_visibility="collapsed",
                            key=f"retrieved_chunk_{i}"
                        )
                        
                        if i < len(result.retrieved_chunks) - 1:
                            st.markdown("---")
                    
                    st.info(f"💡 **Key Insight:** These {len(result.retrieved_chunks)} chunks will be combined into the context for the LLM. The LLM will use this information to answer your question.")
                
                # ============ STEP 3: PROMPT CONSTRUCTION ============
                with st.expander("Step 3: Prompt Construction", expanded=True):
                    st.markdown("""
                    <div class="highlight-box">
                    <strong>What's happening:</strong> We construct a carefully structured prompt that combines 
                    your question with the retrieved context. The prompt has three key sections.
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("### The Anatomy of a RAG Prompt")
                    
                    st.markdown("""
                    A well-structured RAG prompt has **three parts**:
                    
                    | Section | Purpose | What It Contains |
                    |---------|---------|------------------|
                    | **System Prompt** | Sets behavior | Instructions for how the LLM should act |
                    | **Context** | Provides knowledge | The retrieved chunks from your documents |
                    | **User Question** | Specifies task | What you want to know |
                    """)
                    
                    st.markdown("---")
                    
                    # Section 1: System Prompt
                    st.markdown("### 📋 Section 1: System Prompt")
                    st.markdown("""
                    This tells the LLM how to behave. Key instructions:
                    - Use ONLY the provided context
                    - Don't make up information
                    - Admit when context is insufficient
                    """)
                    st.code(pipeline.config.system_prompt, language=None)
                    
                    st.markdown("---")
                    
                    # Section 2: Context
                    st.markdown("### 📚 Section 2: Retrieved Context")
                    st.markdown(f"""
                    This contains the **{len(result.retrieved_chunks)} chunks** we retrieved, formatted for the LLM:
                    - Each chunk is labeled with its source
                    - Chunks are separated by dividers
                    - The LLM uses this as its "knowledge base" for answering
                    """)
                    
                    # Build context display
                    context_preview = ""
                    for i, chunk in enumerate(result.retrieved_chunks):
                        context_preview += f"[Source: {chunk.source}, Chunk {chunk.chunk_index}]\n"
                        context_preview += chunk.text[:200] + "...\n\n---\n\n"
                    
                    st.text_area(
                        "Context (truncated for display):",
                        context_preview,
                        height=200,
                        key="context_preview"
                    )
                    
                    st.markdown("---")
                    
                    # Section 3: Question
                    st.markdown("### ❓ Section 3: User Question")
                    st.markdown("""
                    Finally, we add your question with clear instructions to answer based on the context above.
                    """)
                    st.code(f"Question: {result.question}\n\nPlease answer the question based on the context provided above.", language=None)
                    
                    st.markdown("---")
                    
                    # Full prompt
                    st.markdown("### 📝 Complete Prompt (as sent to LLM)")
                    with st.expander("View Full Prompt Text"):
                        st.text_area(
                            "Full prompt:",
                            result.prompt,
                            height=400,
                            key="full_prompt_display"
                        )
                    
                    # Token estimate
                    estimated_tokens = len(result.prompt.split()) * 1.3
                    st.markdown(f"**Estimated tokens:** ~{int(estimated_tokens):,} (prompt length affects response time and cost)")
                    
                    st.info("💡 **Key Insight:** The quality of your answer depends heavily on the prompt structure. A good prompt constrains the LLM to use only the provided context, reducing hallucinations.")
                
                # ============ STEP 4: LLM GENERATION ============
                with st.expander("Step 4: LLM Generation", expanded=False):
                    st.markdown("""
                    <div class="highlight-box">
                    <strong>What's happening:</strong> The LLM processes the complete prompt and generates 
                    an answer grounded in the retrieved context.
                    </div>
                    """, unsafe_allow_html=True)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Model", result.model_used.split('/')[-1][:20])
                    with col2:
                        st.metric("Temperature", pipeline.config.temperature)
                    with col3:
                        st.metric("Max Tokens", pipeline.config.max_tokens)
                    
                    st.markdown("""
                    **Generation Parameters Explained:**
                    - **Temperature**: Controls randomness (0 = deterministic, 1 = creative)
                    - **Max Tokens**: Limits response length
                    - **Model**: The LLM doing the generation
                    """)
                    
                    st.markdown("### Final Answer")
                    st.markdown(result.answer)
                    
                    st.success("✅ **RAG Complete!** The answer above was generated using your documents as context, reducing hallucination risk.")
                
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")


def main():
    """Main application entry point."""
    init_session_state()
    
    st.title("🔍 RAG From Scratch")
    st.markdown("*An educational demonstration of Retrieval-Augmented Generation*")
    
    render_sidebar()
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📚 Learn",
        "🚶 Step-by-Step Walkthrough",
        "📥 Ingest Documents",
        "❓ Ask Questions"
    ])
    
    with tab1:
        render_learn_tab()
    
    with tab2:
        render_walkthrough_tab()
    
    with tab3:
        render_ingest_tab()
    
    with tab4:
        render_query_tab()
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        📖 See the <code>instructions/</code> folder for detailed documentation with diagrams
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
