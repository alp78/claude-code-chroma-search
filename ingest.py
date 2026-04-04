import os
import sys
import time
import json
import warnings
import chromadb
import fitz
import torch
import psutil
from ebooklib import epub
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.embeddings import Embeddings
from typing import List, Dict, Any, Tuple, Set

warnings.filterwarnings("ignore", category=UserWarning)
fitz.TOOLS.mupdf_display_errors(False)
fitz.TOOLS.mupdf_display_warnings(False)

# --- Configuration ---

SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")
with open(SETTINGS_PATH, "r") as f:
    CFG = json.load(f)

DB_PATH = CFG["paths"]["db"]
DATA_PATH = CFG["paths"]["data"]
SUB_BATCH_SIZE = CFG["ingest"]["sub_batch_size"]
MIGRATE_TO_COSINE = CFG["ingest"]["migrate_to_cosine"]
SUPPORTED_EXTENSIONS = tuple(CFG["ingest"]["supported_extensions"])
BREAKPOINT_THRESHOLD = CFG["ingest"]["breakpoint_threshold"]
MODEL_NAME = CFG["model"]["name"]
TRUST_REMOTE_CODE = CFG["model"]["trust_remote_code"]
DEVICE = CFG["model"]["device"]
DOC_PREFIX = CFG["model"]["document_prefix"]
QUERY_PREFIX = CFG["model"]["query_prefix"]
BATCH_SIZE = CFG["model"]["batch_size"]
COLLECTION_NAME = CFG["chromadb"]["collection_name"]
DISTANCE_METRIC = CFG["chromadb"]["distance_metric"]

if DEVICE == "cuda":
    os.environ["CUDA_VISIBLE_DEVICES"] = CFG["ingest"]["cuda_visible_devices"]


def format_time(seconds: float) -> str:
    seconds_int = int(seconds)
    if seconds_int < 60:
        return f"{seconds_int}s"
    minutes, seconds_rem = divmod(seconds_int, 60)
    return f"{minutes}m{seconds_rem}s"


def format_size(bytes_size: float) -> str:
    size = float(bytes_size)
    for unit in ['B', 'Kb', 'Mb', 'Gb', 'Tb']:
        if size < 1024:
            return f"{size:.2f}{unit}"
        size /= 1024
    return f"{size:.2f}Pb"


class NomicEmbeddings(Embeddings):
    """LangChain-compatible wrapper for SentenceTransformer encoding."""

    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(
            [f"{DOC_PREFIX}{str(t)}" for t in texts],
            batch_size=BATCH_SIZE
        ).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode(f"{QUERY_PREFIX}{str(text)}").tolist()


def extract_text(file_path: str) -> Tuple[str, int]:
    """Extract raw text and page count from PDF, EPUB, or TXT."""
    ext = os.path.splitext(file_path)[1].lower()
    full_content: str = ""
    pages: int = 0
    try:
        if ext == ".pdf":
            with fitz.open(file_path) as doc:
                pages = doc.page_count
                for page in doc:
                    page.clean_contents(sanitize=True)
                    full_content += str(page.get_text("text")) + "\n"
        elif ext == ".epub":
            book = epub.read_epub(file_path, options={"ignore_ncx": True})
            items = list(book.get_items_of_type(9))
            pages = len(items)
            for item in items:
                soup = BeautifulSoup(item.get_content(), "html.parser")
                for tag in soup(["script", "style", "nav", "header", "footer"]):
                    tag.decompose()
                full_content += str(soup.get_text(separator="\n", strip=True)) + "\n\n"
        elif ext == ".txt":
            pages = 1
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                full_content = str(f.read())
    except Exception as e:
        print(f"[ERROR] Extraction failed for {os.path.basename(file_path)}: {e}")
        return "", 0
    return full_content, pages


def get_processed_filenames(collection) -> Set[str]:
    """Paginated scan of collection metadata to support resumable ingestion."""
    processed: Set[str] = set()
    batch_size = 5000
    offset = 0
    total = collection.count()

    if total == 0:
        return processed

    while offset < total:
        batch = collection.get(
            include=["metadatas"],
            limit=batch_size,
            offset=offset
        )
        for meta in batch["metadatas"]:
            if meta and "source" in meta:
                processed.add(str(meta["source"]))
        offset += batch_size

    print(f"[SYSTEM] Scanned {total} chunks, found {len(processed)} unique sources")
    return processed


def process_single_file(
    file_path: str,
    model: SentenceTransformer,
    chunker: SemanticChunker
) -> Dict[str, Any]:
    """Extract, chunk, and embed a single file."""
    start_time = time.time()
    filename = os.path.basename(file_path)
    file_size = os.path.getsize(file_path)

    text, pages = extract_text(file_path)

    if not text.strip():
        return {
            "filename": filename, "documents": [], "size": file_size,
            "pages": pages, "time": 0.0, "error": "EMPTY_TEXT"
        }

    print(f"\n[PROCESSING] {filename} ({format_size(file_size)} | {pages} pages)")

    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        clean_text = str(text)
        text_blocks = [
            clean_text[i:i + SUB_BATCH_SIZE]
            for i in range(0, len(clean_text), SUB_BATCH_SIZE)
        ]
        all_chunks = []

        for i, block in enumerate(text_blocks):
            if len(text_blocks) > 1:
                print(f"  [STEP] Semantic split block {i+1}/{len(text_blocks)}...")
            block_chunks = chunker.split_text(block)
            all_chunks.extend(block_chunks)

        print(f"  [STEP] Embedding {len(all_chunks)} chunks on {DEVICE}...")
        vectors = model.encode(
            [f"{DOC_PREFIX}{str(c)}" for c in all_chunks],
            batch_size=BATCH_SIZE
        ).tolist()

        elapsed = time.time() - start_time
        return {
            "filename": filename,
            "documents": all_chunks,
            "embeddings": vectors,
            "ids": [f"{filename}_{j}" for j in range(len(all_chunks))],
            "metadatas": [{"source": filename, "idx": j} for j in range(len(all_chunks))],
            "size": file_size,
            "pages": pages,
            "time": elapsed,
            "chunk_count": len(all_chunks),
            "error": None
        }
    except Exception as e:
        return {
            "filename": filename, "documents": [], "size": file_size,
            "pages": pages, "time": 0.0, "error": str(e)
        }


def main():
    start_script = time.time()

    # --- Device diagnostics ---

    device = DEVICE
    print("=" * 70)
    print("DEVICE DIAGNOSTICS")
    print("=" * 70)
    print(f"torch.__version__          : {torch.__version__}")
    print(f"Configured device          : {DEVICE}")
    print(f"torch.cuda.is_available()  : {torch.cuda.is_available()}")
    if DEVICE == "cuda":
        if torch.cuda.is_available():
            print(f"GPU Detected               : {torch.cuda.get_device_name(0)}")
            print(f"CUDA Version               : {torch.version.cuda}")
            print(f"Device Count               : {torch.cuda.device_count()}")
        else:
            print("WARNING: CUDA requested but not available. Falling back to CPU.")
            device = "cpu"
    print("=" * 70 + "\n")

    # --- Model init ---

    print(f"Loading {MODEL_NAME} on {device}...")
    model = SentenceTransformer(
        MODEL_NAME,
        trust_remote_code=TRUST_REMOTE_CODE,
        device=device
    )
    chunker = SemanticChunker(
        NomicEmbeddings(model),
        breakpoint_threshold_amount=BREAKPOINT_THRESHOLD
    )
    print(f"Model ready on {device}\n")

    # --- ChromaDB ---

    print("[SYSTEM] Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=DB_PATH)

    # One-time migration: delete old L2 collection to recreate with configured metric
    if MIGRATE_TO_COSINE:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"[SYSTEM] Deleted old collection for {DISTANCE_METRIC} migration")
        except Exception:
            print("[SYSTEM] No existing collection to delete")

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": DISTANCE_METRIC}
    )

    # --- Discover files ---

    processed_filenames = get_processed_filenames(collection)

    all_files = [
        os.path.join(r, f)
        for r, _, fs in os.walk(DATA_PATH)
        for f in fs if f.lower().endswith(SUPPORTED_EXTENSIONS)
    ]
    files_to_process = [
        f for f in all_files
        if os.path.basename(f) not in processed_filenames
    ]

    print(f"[SYSTEM] Total files          : {len(all_files)}")
    print(f"[SYSTEM] Already in DB        : {len(processed_filenames)}")
    print(f"[SYSTEM] New files to process : {len(files_to_process)}")

    if not files_to_process:
        print("[SYSTEM] No new files. Done.")
        return

    # --- Ingest loop ---

    total_chunks = 0
    files_completed = 0
    files_failed = 0

    for file_path in files_to_process:
        res = process_single_file(file_path, model, chunker)
        files_completed += 1

        if res["error"]:
            files_failed += 1
            print(f"[FAILURE] Skipped: {res['filename']} → {res['error']}")
        else:
            collection.add(
                documents=res["documents"],
                embeddings=res["embeddings"],
                ids=res["ids"],
                metadatas=res["metadatas"]
            )
            total_chunks += res['chunk_count']
            print(f"[SUCCESS] Saved: {res['filename']}")
            print(f"  Size: {format_size(res['size'])} | Pages: {res['pages']} | Chunks: {res['chunk_count']} | Time: {format_time(res['time'])}")
            print(f"  Progress: {files_completed}/{len(files_to_process)}")

    # --- Summary ---

    total_elapsed = time.time() - start_script
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Books Added : {files_completed - files_failed}")
    print(f"Books Failed: {files_failed}")
    print(f"Total Chunks: {total_chunks}")
    print(f"Total Time  : {format_time(total_elapsed)}")
    print(f"DB Path     : {DB_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    p = psutil.Process(os.getpid())
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    main()
