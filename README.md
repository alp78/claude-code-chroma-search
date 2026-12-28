# claude-code-chroma-search

[![Checks](https://github.com/alp78/claude-code-chroma-search/actions/workflows/checks.yml/badge.svg)](https://github.com/alp78/claude-code-chroma-search/actions/workflows/checks.yml)
[![Licence](https://img.shields.io/badge/licence-Apache_2.0-1F6FEB)](LICENSE)
![Two Python scripts](https://img.shields.io/badge/Python-two_scripts-3776AB?logo=python&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector_store-FFDE2D)
![No server process](https://img.shields.io/badge/server_process-none-10B981)

A minimal, portable, config-driven solution for ingesting ebook collections (PDF, EPUB, TXT) into a ChromaDB vector store and searching them from Claude Code.

## Why this exists

MCP servers for vector search tend to be heavyweight: they require running persistent services, managing HTTP transports, handling authentication, and wiring up protocol-specific tooling. Most of the time you just want to embed a local knowledge base and query it.

This project is two Python scripts and a JSON config file. No server process, no protocol layer, no framework dependencies beyond the embedding model and ChromaDB. Clone it, point it at your documents, run it.

- **`ingest.py`** — reads your documents, splits them with semantic chunking, embeds them, and stores everything in ChromaDB
- **`search.py`** — queries the vector store and outputs context blocks for Claude or structured JSON
- **`config.json`** — single source of truth for all paths, model parameters, and runtime behavior

## Installation

```bash
git clone https://github.com/alp78/claude-code-chroma-search.git
cd claude-code-chroma-search
python -m venv .kb
```

Activate the virtual environment:

```bash
# Linux / macOS
source .kb/bin/activate

# Windows
.kb\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Enabling CUDA (GPU acceleration)

The default `pip install torch` installs a CPU-only build. For GPU-accelerated embedding you need a CUDA-enabled PyTorch build matched to your GPU architecture.

**Step 1** — Remove the CPU-only torch:

```bash
pip uninstall torch torchvision torchaudio
```

**Step 2** — Install the correct CUDA build for your GPU:

```bash
# Example: RTX 5080 (Blackwell) requires cu128
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Use the table below to find the right index URL for your hardware.

### PyTorch CUDA compatibility by GPU

| GPU Family | Architecture | Recommended Build | Install Command |
|---|---|---|---|
| GTX 10-series (1080, 1070, 1060) | Pascal | `cu118` | `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118` |
| RTX 20-series (2080, 2070, 2060) | Turing | `cu126` | `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126` |
| RTX 30-series (3090, 3080, 3070) | Ampere | `cu126` | `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126` |
| RTX 40-series (4090, 4080, 4070) | Ada Lovelace | `cu126` | `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126` |
| RTX 50-series (5090, 5080, 5070) | Blackwell | `cu128` | `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128` |

> **RTX 50-series requires CUDA 12.8 (cu128) as a hard minimum.** Earlier toolkit versions do not support the Blackwell SM 12.0 compute capability. For all other modern GPUs (20-series through 40-series), cu126 provides the best balance of performance and compatibility.

To run on CPU instead, set `"device": "cpu"` in `config.json` and skip the CUDA install entirely.

### Verify CUDA is working

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

## Usage

### Ingest documents

Place your PDF, EPUB, and TXT files in the data directory (default: `DATA/`), then:

```bash
python ingest.py
```

Ingestion is resumable. Files already in the database are skipped automatically.

### Search

```bash
# Single query
python search.py "semantic chunking strategies"

# Multiple queries (merged and deduplicated)
python search.py "vector embeddings" "cosine similarity"

# Filter by source book
python search.py "kubernetes networking" --source "Kubernetes"

# JSON output
python search.py "transformer architecture" --json

# Collection stats
python search.py --stats
```

## Configuration reference

All behavior is controlled by `config.json`:

```json
{
    "paths": {
        "db": ".chromadb",
        "data": "DATA"
    },
    "model": {
        "name": "nomic-ai/nomic-embed-text-v1.5",
        "trust_remote_code": true,
        "device": "cuda",
        "query_prefix": "search_query: ",
        "document_prefix": "search_document: ",
        "batch_size": 32
    },
    "chromadb": {
        "collection_name": "ebook_kb",
        "distance_metric": "cosine"
    },
    "ingest": {
        "sub_batch_size": 50000,
        "breakpoint_threshold": 95,
        "supported_extensions": [".txt", ".pdf", ".epub"],
        "cuda_visible_devices": "0",
        "migrate_to_cosine": false
    },
    "search": {
        "default_num_results": 20,
        "max_num_results": 50,
        "default_min_relevance": 0.35,
        "default_max_per_source": 3
    }
}
```

### `paths`

| Parameter | Description |
|---|---|
| `db` | Path to the ChromaDB persistent storage directory. Relative to the project root or absolute. |
| `data` | Path to the directory containing source documents for ingestion. |

### `model`

| Parameter | Description |
|---|---|
| `name` | HuggingFace model identifier for the embedding model. Default is `nomic-ai/nomic-embed-text-v1.5`, a 137M-parameter model producing 768-dimensional embeddings with an 8192 token context window. |
| `trust_remote_code` | Required `true` for models like Nomic that ship custom code alongside weights. |
| `device` | Compute device: `"cuda"` for GPU, `"cpu"` for CPU. If `"cuda"` is set but no GPU is available, both scripts fall back to CPU automatically. |
| `query_prefix` | Prefix prepended to search queries before encoding. Nomic models use asymmetric prefixes to distinguish queries from documents. |
| `document_prefix` | Prefix prepended to document chunks before encoding. |
| `batch_size` | Number of texts encoded per forward pass. Higher values use more VRAM but are faster. 32 is a safe default for 16GB GPUs. |

### `chromadb`

| Parameter | Description |
|---|---|
| `collection_name` | Name of the ChromaDB collection. |
| `distance_metric` | Vector similarity metric used by the HNSW index. See the section below for details. |

### `ingest`

| Parameter | Description |
|---|---|
| `sub_batch_size` | Maximum character count per text block sent to the semantic chunker. Large documents are split into blocks of this size before chunking. Prevents OOM on very large files. |
| `breakpoint_threshold` | Percentile threshold (0-100) for the semantic chunker's breakpoint detection. Higher values produce fewer, larger chunks. 95 is aggressive — only major topic shifts trigger a split. |
| `supported_extensions` | File extensions to process during ingestion. |
| `cuda_visible_devices` | Which GPU index to use (only applied when `device` is `"cuda"`). Set to `"0"` for single-GPU systems. |
| `migrate_to_cosine` | One-time flag. Set to `true` to delete and recreate the collection with the configured distance metric. Set back to `false` after migration. |

### `search`

| Parameter | Description |
|---|---|
| `default_num_results` | Number of results returned per query when `-n` is not specified. |
| `max_num_results` | Hard upper limit for results per query, regardless of what the user passes via `-n`. |
| `default_min_relevance` | Minimum relevance score (0.0-1.0) for a result to be included. Computed as `1.0 - (distance / 2.0)` for cosine distance. |
| `default_max_per_source` | Maximum chunks returned from any single source document, to prevent one book from dominating results. |

## Distance metrics

The `distance_metric` setting controls how ChromaDB measures similarity between vectors. This directly affects retrieval quality.

### Cosine (recommended)

```
cosine_distance = 1 - cos(A, B)
```

Measures the angle between two vectors, ignoring magnitude. Two chunks about the same topic will have high cosine similarity regardless of their length or how many times keywords appear. This is the standard choice for text embeddings and the default for this project.

- **Range**: 0 (identical) to 2 (opposite)
- **Best for**: Normalized embeddings, semantic similarity, text retrieval

### L2 (Euclidean)

```
l2_distance = ||A - B||
```

Measures straight-line distance in embedding space. Sensitive to vector magnitude, which means longer documents or chunks with repeated terms can appear artificially distant from short queries. Works well when embeddings are already L2-normalized (at which point it's equivalent to cosine).

- **Range**: 0 to unbounded
- **Best for**: Normalized embeddings where absolute position in space matters

### Inner Product (IP)

```
ip_distance = 1 - dot(A, B)
```

Measures the raw dot product between vectors. Captures both directional similarity and magnitude. Useful when embedding magnitude encodes meaningful information (e.g., document importance or confidence). Rarely the right choice for standard retrieval tasks.

- **Range**: depends on normalization
- **Best for**: Recommendation systems, maximum inner product search (MIPS)

### Why cosine is the default

Nomic Embed v1.5 (and most modern text embedding models) produce normalized vectors where cosine similarity is the intended comparison metric. Using L2 or IP on these embeddings either gives equivalent results (when already normalized) or worse results (when magnitude introduces noise). Cosine is also the most portable choice — switching to a different embedding model in the future will almost certainly still work best with cosine distance.

## Using with Claude Code

The search script is designed to be called by Claude Code via bash tool use. The key is telling Claude where the script lives and when to use it.

### CLAUDE.md instruction

Add the following to your project's `CLAUDE.md` (or your global `~/.claude/CLAUDE.md` to make it available everywhere):

```markdown
## Knowledge Base

You have access to a local vector knowledge base of technical books.
To search it, run:

python /path/to/claude-code-chroma-search/search.py "your query"

Use this whenever:
- The user asks about a topic that would benefit from book-level depth
- You need authoritative reference material beyond your training data
- The user explicitly asks you to check the KB

Tips:
- Use multiple queries for broader coverage: python search.py "query 1" "query 2"
- Use --source to narrow to a specific book: python search.py "topic" --source "BookTitle"
- Use --json for structured output when you need to process results programmatically
- Default output is a context block you can read directly
```

Replace `/path/to/claude-code-chroma-search/` with the actual absolute path to the cloned repo.

### Prompting strategies

**Direct search request:**
> Search the KB for best practices on semantic chunking for RAG pipelines

Claude will run the search script, read the context block, and synthesize an answer grounded in your library.

**Implicit research:**
> I'm implementing a vector search pipeline. What distance metric should I use and why?

If your `CLAUDE.md` instruction includes the "use this whenever the user asks about a topic" guidance, Claude will proactively search the KB before answering.

**Multi-query for broad topics:**
> Search the KB for "kubernetes networking" "service mesh" "ingress controllers"

Multiple queries are merged and deduplicated, giving broader coverage across your collection.

**Scoped to a specific book:**
> Search the KB for transformer attention mechanisms --source "Hugging Face"

Filters results to chunks from matching source filenames only.

### How it works end-to-end

1. Claude reads your `CLAUDE.md` and learns the search command exists
2. When a relevant question comes up, Claude calls `search.py` via its bash tool
3. `search.py` loads the embedding model, encodes the query, and runs a vector similarity search against ChromaDB
4. Results are printed as a context block to stdout
5. Claude reads the output and uses it to ground its response

The context block format is designed for direct LLM consumption — each result includes its source book, relevance score, and the matched text chunk.

## Licence and author

claude-code-chroma-search is published under the [Apache 2.0 licence](LICENSE). You may use, change and redistribute it, companies included, as long as you keep the copyright notice and the [NOTICE](NOTICE) file. The software comes without warranty.

Designed and developed by [PERINGER](https://peringer.ch), IT services in French-speaking Switzerland: data platforms, AI and custom software.
