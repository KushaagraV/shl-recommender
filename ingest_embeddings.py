"""
SHL Catalog Embedding Ingestion
================================
Reads SHL.json produced by scrape_shl.py and:
  1. Builds a rich text chunk for every catalog item.
  2. Generates embeddings using a FREE, locally-runnable sentence-transformer
     model: `sentence-transformers/all-MiniLM-L6-v2`
     (Apache-2.0 license, ~90 MB download, no API key required).
  3. Stores embeddings + metadata in a FAISS flat index persisted to disk.

Requirements (install once):
  pip install faiss-cpu sentence-transformers numpy

Output files:
  shl_index.faiss   – FAISS index binary
  shl_metadata.json – parallel list of metadata dicts (one per vector)
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

# ── Config ───────────────────────────────────────────────────────────────────
INPUT_JSON     = "SHL.json"
FAISS_INDEX    = "shl_index.faiss"
METADATA_FILE  = "shl_metadata.json"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Chunking strategy: each catalog item becomes ONE chunk.
# The chunk text is composed of these fields in order:
CHUNK_FIELDS_ORDER = ["name", "url", "test_types", "remote_testing", "adaptive_irt"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Type-code descriptions ────────────────────────────────────────────────────
TYPE_DESCRIPTIONS = {
    "A": "Ability",
    "B": "Biodata & Situational Judgment",
    "C": "Competency",
    "E": "Assessment Exercise",
    "K": "Knowledge",
    "P": "Personality & Behavior",
    "S": "Simulation",
}


# ── Text builder ─────────────────────────────────────────────────────────────

def build_chunk_text(item: dict[str, Any]) -> str:
    """
    Create a human-readable text chunk for embedding from a catalog item.

    Example output:
        Assessment: .NET Framework 4.5
        URL: https://www.shl.com/products/product-catalog/view/net-framework-4-5/
        Test Type: Knowledge (K)
        Remote Testing: Yes
        Adaptive/IRT: No
    """
    lines = []
    lines.append(f"Assessment: {item['name']}")
    lines.append(f"URL: {item['url']}")

    # Expand type codes to human-readable labels
    type_labels = []
    for code in item.get("test_types", []):
        label = TYPE_DESCRIPTIONS.get(code, code)
        type_labels.append(f"{label} ({code})")
    if type_labels:
        lines.append(f"Test Type: {', '.join(type_labels)}")
    else:
        lines.append("Test Type: Unknown")

    lines.append(f"Remote Testing: {'Yes' if item.get('remote_testing') else 'No'}")
    lines.append(f"Adaptive/IRT: {'Yes' if item.get('adaptive_irt') else 'No'}")

    return "\n".join(lines)


def build_metadata(item: dict[str, Any]) -> dict[str, Any]:
    """
    Build a flat metadata dict to store alongside each FAISS vector.
    All keys are serialisable as JSON.
    """
    return {
        "name":            item["name"],
        "url":             item["url"],
        "test_types":      item.get("test_types", []),
        "remote_testing":  item.get("remote_testing", False),
        "adaptive_irt":    item.get("adaptive_irt", False),
        # Convenience booleans used by the agent
        "is_knowledge":    "K" in item.get("test_types", []),
        "is_personality":  "P" in item.get("test_types", []),
        # Full expanded description
        "type_labels": [
            TYPE_DESCRIPTIONS.get(c, c) for c in item.get("test_types", [])
        ],
    }


# ── Main ingestion pipeline ──────────────────────────────────────────────────

def load_catalog(path: str) -> list[dict]:
    log.info("Loading catalog from %s …", path)
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    items = data.get("items", data) if isinstance(data, dict) else data
    log.info("  %d catalog items loaded.", len(items))
    return items


def generate_embeddings(texts: list[str]) -> np.ndarray:
    """
    Generate embeddings using SentenceTransformers (free, local, no API key).
    Returns a float32 numpy array of shape (N, D).
    """
    log.info("Loading embedding model '%s' …", EMBEDDING_MODEL)
    from sentence_transformers import SentenceTransformer  # lazy import

    model = SentenceTransformer(EMBEDDING_MODEL)
    log.info("Encoding %d text chunk(s) …", len(texts))
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # unit-norm → cosine similarity via dot product
    )
    return embeddings.astype(np.float32)


def build_faiss_index(embeddings: np.ndarray):
    """Build a FAISS flat inner-product index (cosine on normalised vectors)."""
    import faiss  # lazy import

    dim = embeddings.shape[1]
    log.info("Building FAISS IndexFlatIP  (dim=%d, n_vectors=%d) …", dim, len(embeddings))
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    log.info("  Index size: %d vector(s).", index.ntotal)
    return index


def save_faiss_index(index, path: str) -> None:
    import faiss
    faiss.write_index(index, path)
    log.info("FAISS index saved → %s", path)


def save_metadata(metadata_list: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(metadata_list, fh, indent=2, ensure_ascii=False)
    log.info("Metadata saved → %s  (%d records)", path, len(metadata_list))


# ── Search helper (bonus – useful for testing) ───────────────────────────────

def search(query: str, k: int = 5) -> list[dict]:
    """
    Convenience function: load the persisted index and search for top-k results.
    Returns a list of metadata dicts with an extra 'score' key.
    """
    import faiss
    from sentence_transformers import SentenceTransformer

    if not os.path.exists(FAISS_INDEX):
        raise FileNotFoundError(f"Index not found: {FAISS_INDEX}")
    if not os.path.exists(METADATA_FILE):
        raise FileNotFoundError(f"Metadata not found: {METADATA_FILE}")

    index = faiss.read_index(FAISS_INDEX)
    with open(METADATA_FILE, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    model = SentenceTransformer(EMBEDDING_MODEL)
    qvec = model.encode([query], normalize_embeddings=True).astype(np.float32)

    scores, ids = index.search(qvec, k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        entry = dict(metadata[idx])
        entry["score"] = float(score)
        results.append(entry)
    return results


# ── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    # 1. Load catalog
    items = load_catalog(INPUT_JSON)
    if not items:
        log.error("No items found in %s – run scrape_shl.py first.", INPUT_JSON)
        return

    # 2. Build text chunks & metadata
    texts: list[str] = []
    meta_list: list[dict] = []

    for item in items:
        chunk = build_chunk_text(item)
        meta  = build_metadata(item)
        texts.append(chunk)
        meta_list.append(meta)

    log.info("Built %d text chunks.", len(texts))

    # 3. Generate embeddings
    embeddings = generate_embeddings(texts)
    log.info("Embeddings shape: %s", embeddings.shape)

    # 4. Build & persist FAISS index
    index = build_faiss_index(embeddings)
    save_faiss_index(index, FAISS_INDEX)

    # 5. Persist metadata
    save_metadata(meta_list, METADATA_FILE)

    # 6. Quick smoke-test
    log.info("─" * 60)
    log.info("Quick search sanity check …")
    test_queries = [
        "personality test for leadership",
        "knowledge test for Java programming",
        "cognitive ability assessment",
    ]
    try:
        for q in test_queries:
            results = search(q, k=3)
            log.info("\nQuery: %r", q)
            for r in results:
                log.info(
                    "  [%.3f] %-50s  types=%s",
                    r["score"], r["name"][:50], r["test_types"]
                )
    except Exception as exc:
        log.warning("Search smoke-test failed (non-fatal): %s", exc)

    log.info("─" * 60)
    log.info("Ingestion complete ✓")
    log.info("  FAISS index : %s", FAISS_INDEX)
    log.info("  Metadata    : %s", METADATA_FILE)


if __name__ == "__main__":
    main()
