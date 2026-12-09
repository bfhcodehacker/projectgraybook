# Gray Books RAG System

This end-to-end RAG system ingests Volumes 1–8 of Admiral Chester W. Nimitz's WWII Pacific Fleet Command Summary ("Gray Books") from raw OCR text files into a CPU-optimized local Qdrant hybrid vector index and an Ollama-powered chatbot with deterministic Volume, Page, and Oahu Date citations.

## 1. Pipeline Architecture at a Glance

```text
[OCR Text Pages: vol1-001.txt .. vol8-NNN.txt]
   │  • Cross-page paragraph stitching, OCR typo cleanup, acronym protection
   │  • Oahu Date extraction + automatic Dec -> Jan year-rollover tracking
   ▼
[JSONL Chunk Files + Validation Report]
   │  • Verified chronological spans (1941–1945) and page continuity
   ▼
[ingest_gray_books_qdrant.py]
   │  • Enriched embedding_text (day-level theaters + inline WWII acronym glosses)
   │  • Pure ONNX dense vectors (BAAI/bge-base-en-v1.5, 768-dim) + BM25 sparse + full-text index
   ▼
[search_gray_books.py (GrayBooksRetriever)]
   │  • Standard mode: Hybrid Dense + BM25 fused via DBSF -> ONNX Cross-Encoder rerank
   │  • Exhaustive mode: Full-text keyword scroll (with morphological expansions) -> rerank
   ▼
[chat_gray_books.py (GrayBooksChatbot)]
   │  • Local Ollama server (auto-start, GPU acceleration with CPU fallback)
   │  • Recency-anchored inline [Vol X, p. Y | Oahu Date] tags + verified Python footer
```

## 2. Data Preparation, OCR Cleanup & Chunking

- **Cross-Page Stitching & Semantic Splitting** — Reads sequential page files (`vol4-001.txt`, `vol4-002.txt`, etc.), extracts `volume` and `page_number` directly from filenames, stitches paragraphs across page breaks, and splits entries on `(Oahu Date)` headers.
- **Automatic Year-Rollover & OCR Date Resilience** — Normalizes OCR-clipped month headers (`ugust` → `August`, `ecember` → `December`) and increments the active year when transitioning across New Year boundaries (Oct–Dec → Jan–Mar), generating both human-readable `oahu_date` and sortable `iso_date` (`YYYY-MM-DD`) fields.
- **Domain-Aware OCR Correction** — Fixes recurring OCR errors (`TEW GEORGIA` → `NEW GEORGIA`, `cerried` → `carried`, `ComlorPac` → `ComNorPac`) using case-preserving rules and optional external dictionaries (`nd_word_count.txt` mappings) while whitelisting WWII naval abbreviations (`CinCPac`, `ComNorPac`, `DesRon`, `CTG`, `APA`, `AKA`, `DD`, `PT`, etc.).
- **Entry Classification & Validation** (`validate_gray_books_chunks.py`) — Distinguishes narrative `situation_summary` blocks from radio traffic dispatch entries (`originator`, `dtg`, `dispatch_color`) and audits all 8 volumes for page gaps, backward date jumps, and missing date headers.

## 3. Embedding & Qdrant Hybrid Indexing (`ingest_gray_books_qdrant.py`)

- **CPU-First ONNX Stack** (`fastembed`) — Eliminated PyTorch runtime overhead in favor of quantized ONNX Runtime models (`qdrant-client[fastembed]`) so the entire retrieval stack runs fast with low RAM on a CPU-only VPS.
- **Offline Text Enrichment** (`embedding_text` vs. `raw_text`)
  - **Day-Level Theater Inheritance** — Propagates active theaters from a day's situation report onto companion dispatches from the same (`volume`, `oahu_date`).
  - **First-Occurrence Naval Acronym Glossing** — Expands shorthand (`DesRon` → `DesRon (Destroyer Squadron)`, `CTG` → `CTG (Commander Task Group)`, etc.) inside `embedding_text` for vectorization while preserving clean `raw_text` for display and citations.
- **Triple-Index Qdrant Collection** (`./qdrant_gray_books`)
  - **Dense Vector** (`dense`) — 768-dimensional cosine embeddings via `BAAI/bge-base-en-v1.5` (ONNX).
  - **Sparse Vector** (`bm25`) — `Qdrant/bm25` with server-side `Modifier.IDF` weighting for exact naval terms and ship names.
  - **Payload & Full-Text Indexes** — Indexed `volume`, `page_number`, `year`, `iso_date`, `entry_type`, `originator`, `theaters`, plus a word-tokenized `TextIndexParams` index on `raw_text`.

## 4. Dual-Mode Retrieval & Reranking (`search_gray_books.py`)

- **Standard Hybrid Search** (DBSF + Cross-Encoder) — Combines dense semantic and BM25 sparse candidates using Distribution-Based Score Fusion (`models.Fusion.DBSF`) and re-scores the top 20 candidates jointly with the ONNX `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder.
- **Exhaustive Aggregation Mode** (`exhaustive=True`) — Solves the "31 collisions in text vs. 3–4 in chat" bottleneck by detecting list/count queries (`all`, `every`, `list`, `how many`, `total`), expanding morphological roots (`collision` → `collision`, `collisions`, `collided`, `colliding`), scrolling up to 150 matching records via the `raw_text` full-text index, and reranking them chronologically.
- **Metadata Filtering** — Supports filtering by `volume`, `year`, `date_from`/`date_to` (`iso_date` range), `theater`, and `entry_type`.

## 5. Local LLM Chatbot & Citation Enforcement (`chat_gray_books.py`)

- **Local Ollama Integration** — Connects to [http://127.0.0.1:11434/v1](http://127.0.0.1:11434/v1) via the OpenAI-compatible SDK (requiring no real API key), auto-launching `ollama serve` if needed and selecting CPU-friendly 4B–8B models (`qwen3:8b`, `llama3.1:8b`, `gemma4:e4b`) with automatic CUDA GPU acceleration when available and CPU fallback otherwise.
- **Context & Output Sizing** — Configures `num_ctx: 8192` and `num_predict: 2048` so multi-dozen exhaustive retrieval results aren't silently truncated.
- **Guaranteed Citations**
  - Stamps every excerpt line with `[Vol X, p. Y | Oahu Date]` and repeats the inline citation rule at the end of the user prompt to overcome recency drop-off on large result sets.
  - Deterministically builds and appends the deduplicated `Sources Consulted:` footer in Python directly from Qdrant payload metadata.
