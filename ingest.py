"""
ingest.py
=========
Reads `clean_reviews.csv`, generates sentence embeddings with
`all-MiniLM-L6-v2`, and persists them into a local ChromaDB collection.

Usage
-----
    python ingest.py                          # uses clean_reviews.csv in cwd
    python ingest.py --csv path/to/data.csv   # custom CSV path
    python ingest.py --batch-size 256         # tweak batch size for large files

Expected CSV columns
--------------------
The script looks for a review text column in this priority order:
    clean_review → Text → review → text
And an optional sentiment column:
    sentiment → Sentiment

Run this ONCE before launching the Streamlit app. Re-running will
reset the collection and re-ingest everything from scratch.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from dotenv import load_dotenv

# ── Configuration ────────────────────────────────────────────────────────────

load_dotenv()

CHROMA_PERSIST_DIR = os.getenv("CHROMA_DB_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "product_reviews")
EMBEDDING_MODEL    = "all-MiniLM-L6-v2" # must match app.py

# Candidate column names (checked in order)
TEXT_COLUMN_CANDIDATES      = ["clean_review", "Text", "review", "text"]
SENTIMENT_COLUMN_CANDIDATES = ["sentiment", "Sentiment"]


# ── Helpers ──────────────────────────────────────────────────────────────────

def detect_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first candidate column that exists in df, or None."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def load_reviews(csv_path: str) -> tuple[list[str], list[dict]]:
    """
    Load the CSV and return (texts, metadatas) ready for ChromaDB.

    Each metadata dict carries at least 'row_index'; optionally 'sentiment'
    when that column is present so we can filter later.
    """
    print(f"📂  Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"    → {len(df):,} rows × {len(df.columns)} columns found")

    # ── Identify text column ──────────────────────────────────────────────
    text_col = detect_column(df, TEXT_COLUMN_CANDIDATES)
    if text_col is None:
        print(
            "❌  Could not find a review text column.\n"
            f"    Tried: {TEXT_COLUMN_CANDIDATES}\n"
            f"    Available columns: {list(df.columns)}"
        )
        sys.exit(1)
    print(f"    → Using text column : '{text_col}'")

    # ── Identify optional sentiment column ───────────────────────────────
    sentiment_col = detect_column(df, SENTIMENT_COLUMN_CANDIDATES)
    if sentiment_col:
        print(f"    → Using sentiment column : '{sentiment_col}'")
    else:
        print("    → No sentiment column found; metadata will not include it")

    # ── Clean: drop nulls, reset index ───────────────────────────────────
    before = len(df)
    df = df.dropna(subset=[text_col]).reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"    → Dropped {dropped:,} rows with null review text")

    # ── Build lists ───────────────────────────────────────────────────────
    texts: list[str] = df[text_col].astype(str).tolist()

    metadatas: list[dict] = []
    for i, row in df.iterrows():
        meta: dict = {"row_index": int(i)}
        if sentiment_col:
            # Store sentiment as a plain string; guard against NaN
            sentiment_val = row[sentiment_col]
            meta["sentiment"] = (
                str(sentiment_val) if pd.notna(sentiment_val) else "unknown"
            )
        metadatas.append(meta)

    return texts, metadatas


def build_chroma_collection(
    texts: list[str],
    metadatas: list[dict],
    batch_size: int,
) -> chromadb.Collection:
    """
    Embed texts in batches, wipe any existing collection, and upsert all
    documents into a fresh ChromaDB persistent collection.

    ChromaDB can manage embeddings internally, but we generate them
    ourselves with SentenceTransformer so we control the model precisely
    and can show a progress bar.
    """

    # ── Load embedding model ──────────────────────────────────────────────
    print(f"\n🔧  Loading embedding model: {EMBEDDING_MODEL}")
    t0 = time.time()
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    print(f"    → Model loaded in {time.time() - t0:.1f}s")

    # ── Set up ChromaDB client (persistent) ───────────────────────────────
    print(f"\n🗄️   Connecting to ChromaDB at: {CHROMA_PERSIST_DIR}")
    client = chromadb.PersistentClient(
        path=CHROMA_PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False),
    )

    # Drop & recreate the collection so re-runs are idempotent
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        print(f"    → Deleting existing collection '{COLLECTION_NAME}'")
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        # ChromaDB will store our pre-computed embeddings as-is
        metadata={"hnsw:space": "cosine"},
    )
    print(f"    → Created fresh collection '{COLLECTION_NAME}'")

    # ── Embed & upsert in batches ─────────────────────────────────────────
    total = len(texts)
    print(f"\n✨  Embedding {total:,} reviews in batches of {batch_size} …\n")

    for start in tqdm(range(0, total, batch_size), unit="batch", desc="Ingesting"):
        end = min(start + batch_size, total)

        batch_texts     = texts[start:end]
        batch_metadatas = metadatas[start:end]
        batch_ids       = [f"review_{i}" for i in range(start, end)]

        # Generate embeddings (returns numpy array)
        batch_embeddings = model.encode(
            batch_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        collection.upsert(
            ids=batch_ids,
            documents=batch_texts,
            embeddings=batch_embeddings.tolist(),  # ChromaDB expects plain list
            metadatas=batch_metadatas,
        )

    final_count = collection.count()
    print(f"\n✅  Ingestion complete — {final_count:,} documents stored in ChromaDB")
    return collection


# ── CLI Entry-point ───────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest clean_reviews.csv into a ChromaDB vector store."
    )
    parser.add_argument(
        "--csv",
        default="clean_reviews.csv",
        help="Path to the cleaned reviews CSV (default: clean_reviews.csv)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Number of reviews to embed per batch (default: 128)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"❌  CSV file not found: {csv_path.resolve()}")
        sys.exit(1)

    # 1. Load & validate CSV
    texts, metadatas = load_reviews(str(csv_path))

    if not texts:
        print("❌  No usable review rows found after cleaning. Aborting.")
        sys.exit(1)

    # 2. Embed & store in ChromaDB
    build_chroma_collection(texts, metadatas, batch_size=args.batch_size)

    print(
        "\n🚀  Next step: launch the Streamlit app with\n"
        "       streamlit run app.py\n"
    )


if __name__ == "__main__":
    main()
