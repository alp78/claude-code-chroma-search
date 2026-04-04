import argparse
import sys
import json
import os
import warnings
import contextlib
import io
import chromadb
import torch
import logging
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional
from collections import defaultdict

# On Windows the default console encoding is cp1252, which raises UnicodeEncodeError
# on em-dashes, curly quotes, and other characters common in ebooks.
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_VERBOSITY"] = "error"

# --- Configuration ---

SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")
with open(SETTINGS_PATH, "r") as f:
    CFG = json.load(f)

DB_PATH = CFG["paths"]["db"]
COLLECTION_NAME = CFG["chromadb"]["collection_name"]
MODEL_NAME = CFG["model"]["name"]
TRUST_REMOTE_CODE = CFG["model"]["trust_remote_code"]
DEVICE = CFG["model"]["device"]
QUERY_PREFIX = CFG["model"]["query_prefix"]
DEFAULT_NUM_RESULTS = CFG["search"]["default_num_results"]
MAX_NUM_RESULTS = CFG["search"]["max_num_results"]
DEFAULT_MIN_RELEVANCE = CFG["search"]["default_min_relevance"]
DEFAULT_MAX_PER_SOURCE = CFG["search"]["default_max_per_source"]


def resolve_device() -> str:
    """Return configured device, falling back to CPU if CUDA is unavailable."""
    if DEVICE == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available. Falling back to CPU.", file=sys.stderr)
        return "cpu"
    return DEVICE


def load_model() -> SentenceTransformer:
    """Load embedding model on the resolved device."""
    device = resolve_device()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stderr(io.StringIO()):
            model = SentenceTransformer(
                MODEL_NAME,
                trust_remote_code=TRUST_REMOTE_CODE,
                device=device
            )
    return model


def search(
    model: SentenceTransformer,
    collection,
    query: str,
    n_results: int = 20,
    min_relevance: float = 0.35,
    source_filter: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Run a single query and return results above the relevance threshold."""
    query_vector = model.encode(f"{QUERY_PREFIX}{query}").tolist()

    where_filter = None
    if source_filter:
        where_filter = {"source": {"$contains": source_filter}}

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
        where=where_filter
    )

    if not results["documents"] or not results["documents"][0]:
        return []

    filtered = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        relevance = 1.0 - (dist / 2.0)
        if relevance >= min_relevance:
            filtered.append({
                "source": meta.get("source", "unknown"),
                "relevance": round(relevance, 4),
                "text": doc.strip().encode("utf-8", errors="replace").decode("utf-8")
            })

    return filtered


def deduplicate_by_source(results: List[Dict], max_per_source: int = 3) -> List[Dict]:
    """Cap chunks per source to prevent single-book dominance."""
    counts = defaultdict(int)
    deduped = []
    for r in results:
        if counts[r["source"]] < max_per_source:
            deduped.append(r)
            counts[r["source"]] += 1
    return deduped


def multi_query_search(
    model: SentenceTransformer,
    collection,
    queries: List[str],
    n_results: int = 20,
    min_relevance: float = 0.35,
    source_filter: Optional[str] = None,
    max_per_source: int = 3
) -> List[Dict]:
    """Run multiple queries, merge, deduplicate, and rank results."""
    seen_texts = set()
    merged = []

    for q in queries:
        hits = search(model, collection, q, n_results, min_relevance, source_filter)
        for h in hits:
            text_key = h["text"][:200]
            if text_key not in seen_texts:
                seen_texts.add(text_key)
                h["query"] = q
                merged.append(h)

    merged.sort(key=lambda x: x["relevance"], reverse=True)
    return deduplicate_by_source(merged, max_per_source)


def format_context(results: List[Dict], queries: List[str]) -> str:
    """Plain text output optimized for LLM context injection."""
    lines = []
    lines.append("\n--- START OF CONTEXT FOR CLAUDE ---\n")
    lines.append(f"Queries: {', '.join(queries)}\n")
    lines.append(f"Results: {len(results)} relevant chunks\n")

    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] Source: {r['source']} | Relevance: {r['relevance']:.4f}")
        if "query" in r:
            lines.append(f"    Matched query: {r['query']}")
        lines.append(r["text"])
        lines.append("\n---\n")

    lines.append("--- END OF CONTEXT ---")
    return "\n".join(lines)


def format_json(results: List[Dict]) -> str:
    """Structured JSON output."""
    return json.dumps(results, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        description="Search ebook KB (ChromaDB) for Claude Code / Obsidian enrichment"
    )
    parser.add_argument(
        "queries",
        nargs="*",
        default=[],
        help="One or more search queries. Multiple queries are merged and deduplicated."
    )
    parser.add_argument(
        "-n", "--num-results",
        type=int, default=DEFAULT_NUM_RESULTS,
        help=f"Results per query (default: {DEFAULT_NUM_RESULTS}, max: {MAX_NUM_RESULTS})"
    )
    parser.add_argument(
        "-m", "--min-relevance",
        type=float, default=DEFAULT_MIN_RELEVANCE,
        help=f"Minimum relevance score 0.0-1.0 (default: {DEFAULT_MIN_RELEVANCE})"
    )
    parser.add_argument(
        "--max-per-source",
        type=int, default=DEFAULT_MAX_PER_SOURCE,
        help=f"Max chunks from a single book (default: {DEFAULT_MAX_PER_SOURCE})"
    )
    parser.add_argument(
        "--source",
        type=str, default=None,
        help="Filter by source filename pattern (e.g., 'Kleppmann' or 'dbt')"
    )
    parser.add_argument(
        "--context",
        action="store_true",
        help="Output clean text block for Claude (default output mode)"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show collection statistics and exit"
    )
    parser.add_argument(
        "--db-path",
        default=DB_PATH,
        help="ChromaDB path"
    )

    args = parser.parse_args()
    args.num_results = min(args.num_results, MAX_NUM_RESULTS)

    client = chromadb.PersistentClient(path=args.db_path)
    collection = client.get_collection(name=COLLECTION_NAME)

    if args.stats:
        count = collection.count()
        print(f"Collection : {COLLECTION_NAME}")
        print(f"Total chunks: {count}")
        print(f"DB path    : {args.db_path}")
        return

    if not args.queries:
        print("ERROR: At least one search query is required.", file=sys.stderr)
        sys.exit(1)

    model = load_model()

    print(f"Searching: {args.queries}", file=sys.stderr)
    results = multi_query_search(
        model, collection,
        queries=args.queries,
        n_results=args.num_results,
        min_relevance=args.min_relevance,
        source_filter=args.source,
        max_per_source=args.max_per_source
    )

    if not results:
        print("No sufficiently relevant results found.")
        return

    if args.json:
        print(format_json(results))
    else:
        print(format_context(results, args.queries))


if __name__ == "__main__":
    main()
