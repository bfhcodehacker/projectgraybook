import json
import uuid
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

# CPU-optimized ONNX configuration
CHUNKS_DIR = "."
CHUNKS_GLOB = "*vol*.jsonl"
QDRANT_PATH = "./qdrant_gray_books"
COLLECTION_NAME = "navy_gray_books"
DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # 384-dim quantized ONNX (~67 MB)
SPARSE_MODEL_NAME = "Qdrant/bm25"
BATCH_SIZE = 128


def load_all_chunks(input_dir: str, glob_pattern: str) -> list[dict]:
    """Loads all JSONL chunk records across Volumes 1–8."""
    base = Path(input_dir)
    files = sorted(base.glob(glob_pattern))
    if not files:
        raise FileNotFoundError(
            f"No JSONL files matching '{glob_pattern}' found in {base.resolve()}"
        )

    records = []
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    print(f"Loaded {len(records):,} chunks across {len(files)} JSONL files.")
    return records


def string_to_uuid(chunk_id: str) -> str:
    """Generates a deterministic UUIDv5 from a string chunk ID."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def create_hybrid_collection(
    client: QdrantClient,
    collection_name: str,
    dense_dim: int,
    recreate: bool = True,
):
    """Creates a Qdrant collection with Dense, BM25 Sparse, and Full-Text indexes."""
    if recreate and client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

        # Standard metadata payload indexes
        for field_name, field_type in [
            ("volume", models.PayloadSchemaType.INTEGER),
            ("page_number", models.PayloadSchemaType.INTEGER),
            ("year", models.PayloadSchemaType.INTEGER),
            ("iso_date", models.PayloadSchemaType.KEYWORD),
            ("entry_type", models.PayloadSchemaType.KEYWORD),
            ("originator", models.PayloadSchemaType.KEYWORD),
            ("theaters", models.PayloadSchemaType.KEYWORD),
        ]:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_type,
            )

        # Full-text word index on raw_text for exhaustive keyword scroll queries
        client.create_payload_index(
            collection_name=collection_name,
            field_name="raw_text",
            field_schema=models.TextIndexParams(
                type="text",
                tokenizer=models.TokenizerType.WORD,
                min_token_len=3,
                max_token_len=30,
                lowercase=True,
            ),
        )


def ingest_chunks(
    input_dir: str = CHUNKS_DIR,
    glob_pattern: str = CHUNKS_GLOB,
    qdrant_path: str = QDRANT_PATH,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = BATCH_SIZE,
):
    records = load_all_chunks(input_dir, glob_pattern)

    print(f"Loading ONNX dense model '{DENSE_MODEL_NAME}'...")
    dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)
    dense_dim = len(next(dense_model.embed(["dimension check"])))

    print(f"Loading BM25 sparse model '{SPARSE_MODEL_NAME}'...")
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)

    client = QdrantClient(path=qdrant_path)
    create_hybrid_collection(
        client=client,
        collection_name=collection_name,
        dense_dim=dense_dim,
        recreate=True,
    )

    total = len(records)
    for start in range(0, total, batch_size):
        batch = records[start : start + batch_size]
        texts = [rec["text"] for rec in batch]

        dense_embeddings = list(dense_model.passage_embed(texts, batch_size=batch_size))
        sparse_embeddings = list(sparse_model.embed(texts, batch_size=batch_size))

        points = []
        for rec, dense_vec, sparse_vec in zip(
            batch, dense_embeddings, sparse_embeddings
        ):
            meta = rec.get("metadata", {})
            payload = {
                "chunk_id": rec["id"],
                "text": rec["text"],
                "raw_text": rec["raw_text"],
                **meta,
            }
            points.append(
                models.PointStruct(
                    id=string_to_uuid(rec["id"]),
                    vector={
                        "dense": dense_vec.tolist(),
                        "bm25": models.SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },
                    payload=payload,
                )
            )

        client.upsert(collection_name=collection_name, points=points)
        processed = min(start + batch_size, total)
        if processed % (batch_size * 10) == 0 or processed == total:
            print(f"Ingested {processed:,} / {total:,} chunks...")

    info = client.get_collection(collection_name)
    print(
        f"\nDone! Collection '{collection_name}' at '{qdrant_path}' "
        f"contains {info.points_count:,} points."
    )


if __name__ == "__main__":
    ingest_chunks()