import argparse
import re

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

QDRANT_PATH = "./qdrant_gray_books"
COLLECTION_NAME = "navy_gray_books"
DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL_NAME = "Qdrant/bm25"
RERANKER_MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"  # ~80 MB ONNX cross-encoder for fast CPU reranking

KEYWORD_EXPANSIONS = {
    "collision": ["collision", "collisions", "collided", "colliding"],
    "collided": ["collision", "collisions", "collided", "colliding"],
    "sunk": ["sunk", "sinking", "sank", "torpedoed"],
    "typhoon": ["typhoon", "typhoons", "hurricane", "storm"],
    "friendly fire": ["friendly fire", "mistaken identity", "fired on own"],
}


class GrayBooksRetriever:
    def __init__(
        self,
        qdrant_path: str = QDRANT_PATH,
        collection_name: str = COLLECTION_NAME,
    ):
        self.collection_name = collection_name

        print(f"Connecting to Qdrant at '{qdrant_path}'...")
        self.client = QdrantClient(path=qdrant_path)

        print("Loading ONNX retrieval & reranking models for CPU...")
        self.dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)
        self.sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
        self.reranker = TextCrossEncoder(model_name=RERANKER_MODEL_NAME)

    def _build_filter(
        self,
        volume: int | None = None,
        year: int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        theater: str | None = None,
        entry_type: str | None = None,
        keyword_any: list[str] | None = None,
    ) -> models.Filter | None:
        must_conditions = []
        should_conditions = []

        if volume is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="volume", match=models.MatchValue(value=volume)
                )
            )
        if year is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="year", match=models.MatchValue(value=year)
                )
            )
        if theater:
            must_conditions.append(
                models.FieldCondition(
                    key="theaters", match=models.MatchValue(value=theater.upper())
                )
            )
        if entry_type:
            must_conditions.append(
                models.FieldCondition(
                    key="entry_type", match=models.MatchValue(value=entry_type)
                )
            )
        if date_from or date_to:
            must_conditions.append(
                models.FieldCondition(
                    key="iso_date",
                    range=models.Range(gte=date_from, lte=date_to),
                )
            )
        if keyword_any:
            for kw in keyword_any:
                should_conditions.append(
                    models.FieldCondition(
                        key="raw_text",
                        match=models.MatchText(text=kw),
                    )
                )

        if not must_conditions and not should_conditions:
            return None

        return models.Filter(
            must=must_conditions or None,
            should=should_conditions or None,
        )

    def _extract_anchor_keywords(self, query: str) -> list[str] | None:
        tokens = re.findall(r"[a-zA-Z0-9-]+", query.lower())
        for tok in tokens:
            if tok in KEYWORD_EXPANSIONS:
                return KEYWORD_EXPANSIONS[tok]
        return None

    def search(
        self,
        query: str,
        top_k: int = 6,
        candidate_pool: int = 20,
        exhaustive: bool = False,
        volume: int | None = None,
        year: int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        theater: str | None = None,
        entry_type: str | None = None,
    ) -> list[dict]:
        """Two-stage ONNX retrieval tuned for low-latency CPU execution."""
        if exhaustive:
            candidate_pool = max(candidate_pool, 60)
            top_k = max(top_k, 35)

        anchor_keywords = self._extract_anchor_keywords(query) if exhaustive else None

        # Path A: Exhaustive Keyword Scroll + ONNX Cross-Encoder Reranking
        if exhaustive and anchor_keywords:
            exact_filter = self._build_filter(
                volume=volume,
                year=year,
                date_from=date_from,
                date_to=date_to,
                theater=theater,
                entry_type=entry_type,
                keyword_any=anchor_keywords,
            )
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=exact_filter,
                limit=150,
                with_payload=True,
                with_vectors=False,
            )
            if records:
                docs = [pt.payload["text"] for pt in records]
                rerank_scores = list(self.reranker.rerank(query, docs, batch_size=32))
                results = []
                for pt, ce_score in zip(records, rerank_scores):
                    payload = dict(pt.payload)
                    payload["rrf_score"] = 1.0
                    payload["rerank_score"] = float(ce_score)
                    results.append(payload)
                results.sort(key=lambda x: (x.get("iso_date") or "", -x["rerank_score"]))
                return results[:top_k]

        # Path B: Standard Hybrid Dense + BM25 RRF + ONNX Cross-Encoder Reranking
        query_filter = self._build_filter(
            volume=volume,
            year=year,
            date_from=date_from,
            date_to=date_to,
            theater=theater,
            entry_type=entry_type,
        )

        dense_raw = next(self.dense_model.query_embed(query))
        dense_query = dense_raw.tolist()

        sparse_raw = next(self.sparse_model.query_embed(query))
        sparse_query = models.SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )

        hybrid_response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using="dense",
                    filter=query_filter,
                    limit=candidate_pool,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using="bm25",
                    filter=query_filter,
                    limit=candidate_pool,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=candidate_pool,
            with_payload=True,
        )

        candidates = hybrid_response.points
        if not candidates:
            return []

        docs = [hit.payload["text"] for hit in candidates]
        rerank_scores = list(self.reranker.rerank(query, docs, batch_size=32))

        ranked_results = []
        for hit, ce_score in zip(candidates, rerank_scores):
            payload = dict(hit.payload)
            payload["rrf_score"] = float(hit.score)
            payload["rerank_score"] = float(ce_score)
            ranked_results.append(payload)

        ranked_results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return ranked_results[:top_k]


def main():
    parser = argparse.ArgumentParser(
        description="CPU-optimized ONNX Hybrid + Cross-Encoder search over the Gray Books"
    )
    parser.add_argument("query", type=str, help="Question or search query")
    parser.add_argument("--top-k", type=int, default=6, help="Final results to return")
    parser.add_argument("--candidates", type=int, default=20, help="Stage 1 candidate pool")
    parser.add_argument("--exhaustive", action="store_true", help="Enable exhaustive keyword scroll")
    parser.add_argument("--volume", type=int, default=None, help="Filter by volume (1-8)")
    parser.add_argument("--year", type=int, default=None, help="Filter by year (1941-1945)")
    parser.add_argument("--date-from", type=str, default=None, help="Start ISO date (YYYY-MM-DD)")
    parser.add_argument("--date-to", type=str, default=None, help="End ISO date (YYYY-MM-DD)")
    parser.add_argument("--theater", type=str, default=None, help="Filter by theater (e.g. KISKA)")
    parser.add_argument(
        "--type",
        dest="entry_type",
        choices=["situation_summary", "dispatch"],
        default=None,
        help="Filter by entry type",
    )
    args = parser.parse_args()

    retriever = GrayBooksRetriever()
    results = retriever.search(
        query=args.query,
        top_k=args.top_k,
        candidate_pool=args.candidates,
        exhaustive=args.exhaustive,
        volume=args.volume,
        year=args.year,
        date_from=args.date_from,
        date_to=args.date_to,
        theater=args.theater,
        entry_type=args.entry_type,
    )

    print(f"\nTop {len(results)} Reranked Results for: '{args.query}'")
    print("=" * 88)
    for rank, item in enumerate(results, start=1):
        print(
            f"{rank}. [Rerank: {item['rerank_score']:+.4f} | RRF: {item['rrf_score']:.4f}] "
            f"Vol {item['volume']}, p. {item['page_number']} | {item['oahu_date']} ({item['entry_type']})"
        )
        print(f"   {item['raw_text']}\n")


if __name__ == "__main__":
    main()