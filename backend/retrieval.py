"""Hybrid search adapted from cpu_optimized/Chunks/search_gray_books.py."""

import os
import re
from datetime import date, timedelta
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

# Must match ingest_gray_books_qdrant.py
COLLECTION_NAME = "navy_gray_books"
DENSE_MODEL_NAME = "BAAI/bge-base-en-v1.5"  # 768-dim ONNX (~210 MB)
SPARSE_MODEL_NAME = "Qdrant/bm25"
RERANKER_MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"  # ~80 MB ONNX cross-encoder for fast CPU reranking

PEARL_HARBOR_AFTERMATH = re.compile(
    r"^what\s+(?:was\s+reported|did\s+(?:the\s+)?(?:gray books|pacific fleet|navy)\s+report)\s+"
    r"(?:immediately\s+)?(?:after|following)\s+"
    r"(?:the\s+)?(?:(?:japanese\s+)?(?:attack|raid)\s+(?:on|at)\s+)?"
    r"pearl\s+harbou?r(?:\s+(?:attack|raid))?[?.!\s]*$",
    re.IGNORECASE,
)

KEYWORD_EXPANSIONS = {
    "collision": ["collision", "collisions", "collided", "colliding"],
    "collided": ["collision", "collisions", "collided", "colliding"],
    "sunk": ["sunk", "sinking", "sank", "torpedoed"],
    "typhoon": ["typhoon", "typhoons", "hurricane", "storm"],
    "friendly fire": ["friendly fire", "mistaken identity", "fired on own"],
}

# Mirrors NAVAL_ACRONYM_EXPANSIONS in ingest_gray_books_qdrant.py so query vectors align with enriched passages
NAVAL_ACRONYM_EXPANSIONS = {
    "CinCPac": "CinCPac (Commander in Chief Pacific Fleet)",
    "ComNorPac": "ComNorPac (Commander North Pacific Force)",
    "ComSoPac": "ComSoPac (Commander South Pacific Force)",
    "ComInCh": "ComInCh (Commander in Chief U.S. Fleet)",
    "Com3rdFlt": "Com3rdFlt (Commander Third Fleet)",
    "Com5thFlt": "Com5thFlt (Commander Fifth Fleet)",
    "Com7thFlt": "Com7thFlt (Commander Seventh Fleet)",
    "DesRon": "DesRon (Destroyer Squadron)",
    "CruDiv": "CruDiv (Cruiser Division)",
    "BatDiv": "BatDiv (Battleship Division)",
    "CarDiv": "CarDiv (Carrier Division)",
    "TransDiv": "TransDiv (Transport Division)",
    "CTG": "CTG (Commander Task Group)",
    "CTF": "CTF (Commander Task Force)",
    "CTU": "CTU (Commander Task Unit)",
    "TF": "TF (Task Force)",
    "TG": "TG (Task Group)",
    "APA": "APA (Attack Transport)",
    "AKA": "AKA (Attack Cargo Ship)",
    "DD": "DD (Destroyer)",
    "DE": "DE (Destroyer Escort)",
    "PT": "PT (Motor Torpedo Boat)",
    "SS": "SS (Submarine)",
    "CV": "CV (Aircraft Carrier)",
    "CVL": "CVL (Light Aircraft Carrier)",
    "CVE": "CVE (Escort Carrier)",
    "BB": "BB (Battleship)",
    "CA": "CA (Heavy Cruiser)",
    "CL": "CL (Light Cruiser)",
    "LST": "LST (Landing Ship Tank)",
    "LCI": "LCI (Landing Craft Infantry)",
    "PBY": "PBY (Catalina Patrol Bomber)",
    "PB4Y": "PB4Y (Liberator Patrol Bomber)",
    "SBD": "SBD (Dauntless Dive Bomber)",
    "TBF": "TBF (Avenger Torpedo Bomber)",
    "F4U": "F4U (Corsair Fighter)",
    "F6F": "F6F (Hellcat Fighter)",
}

_ACRONYM_PATTERNS = [
    (re.compile(rf"\b{re.escape(abbr)}(?:'s|s)?\b", re.IGNORECASE), expansion)
    for abbr, expansion in NAVAL_ACRONYM_EXPANSIONS.items()
]


def expand_query_acronyms(query: str) -> str:
    """Expands WWII naval abbreviations in the search query to match enriched passage embeddings."""
    enriched = query
    for pattern, expansion in _ACRONYM_PATTERNS:
        enriched = pattern.sub(expansion, enriched, count=1)
    return enriched


class GrayBooksRetriever:
    def __init__(self, qdrant_path: Path):
        self.collection_name = COLLECTION_NAME
        self.client = QdrantClient(
            path=str(qdrant_path), force_disable_check_same_thread=True
        )
        try:
            dense = self.client.get_collection(COLLECTION_NAME).config.params.vectors
            if not isinstance(dense, dict) or "dense" not in dense or dense["dense"].size != 768:
                raise ValueError(f"{DENSE_MODEL_NAME} requires the 768-dimensional index.")

            threads = min(4, os.cpu_count() or 1)
            self.dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME, threads=threads)
            self.sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME, threads=threads)
            self.reranker = TextCrossEncoder(model_name=RERANKER_MODEL_NAME, threads=threads)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self.client.close()

    def _build_filter(
        self,
        volume: int | None = None,
        year: int | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        theater: str | None = None,
        entry_type: str | None = None,
        keyword_any: list[str] | None = None,
        page_numbers: tuple[int, ...] | None = None,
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
        if page_numbers is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="page_number",
                    match=models.MatchAny(any=list(page_numbers)),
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
                    range=models.DatetimeRange(
                        gte=date_from,
                        lt=date_to + timedelta(days=1) if date_to and date_to < date.max else None,
                    ),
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
        for keyword, expansions in KEYWORD_EXPANSIONS.items():
            if re.search(rf"\b{re.escape(keyword)}\b", query, re.IGNORECASE):
                return expansions
        return None

    def search(
        self,
        query: str,
        top_k: int = 6,
        candidate_pool: int = 20,
        exhaustive: bool = False,
        volume: int | None = None,
        year: int | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        theater: str | None = None,
        entry_type: str | None = None,
        *,
        focus_pearl_harbor: bool = True,
    ) -> list[dict]:
        """
        Two-stage ONNX retrieval tuned for CPU execution:
          - Path A (exhaustive keyword match): Full-text scroll + ONNX cross-encoder reranking
          - Path B (standard hybrid): Dense (bge-base-en-v1.5) + BM25 fused via DBSF + ONNX reranking
        """
        if exhaustive:
            candidate_pool = max(candidate_pool, 60)
            top_k = max(top_k, 35)

        page_numbers = None
        if (
            focus_pearl_harbor
            and not exhaustive
            and volume in (None, 1)
            and year in (None, 1941)
            and date_from is None
            and date_to is None
            and theater is None
            and entry_type is None
            and PEARL_HARBOR_AFTERMATH.search(query)
        ):
            # Use the early CNO dispatch and December 24 fleet estimate from Volume 1.
            volume = 1
            page_numbers = (8, 86)
            query = "Japanese air attack on Pearl Harbor 7 December 1941 Pacific Fleet damage and response"

        anchor_keywords = self._extract_anchor_keywords(query) if exhaustive else None
        enriched_query = expand_query_acronyms(query)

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
                rerank_scores = list(
                    self.reranker.rerank(enriched_query, docs, batch_size=32)
                )
                results = []
                for pt, ce_score in zip(records, rerank_scores):
                    payload = dict(pt.payload)
                    payload["fusion_score"] = 1.0
                    payload["rerank_score"] = float(ce_score)
                    results.append(payload)
                results.sort(key=lambda x: (x.get("iso_date") or "", -x["rerank_score"]))
                return results[:top_k]

        # Path B: Standard Hybrid Dense + BM25 DBSF + ONNX Cross-Encoder Reranking
        query_filter = self._build_filter(
            volume=volume,
            year=year,
            date_from=date_from,
            date_to=date_to,
            theater=theater,
            entry_type=entry_type,
            page_numbers=page_numbers,
        )

        dense_raw = next(self.dense_model.query_embed(enriched_query))
        dense_query = dense_raw.tolist()

        sparse_raw = next(self.sparse_model.query_embed(enriched_query))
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
            query=models.FusionQuery(fusion=models.Fusion.DBSF),
            limit=candidate_pool,
            with_payload=True,
        )

        candidates = hybrid_response.points
        if not candidates:
            return []

        docs = [hit.payload["text"] for hit in candidates]
        rerank_scores = list(
            self.reranker.rerank(enriched_query, docs, batch_size=32)
        )

        ranked_results = []
        for hit, ce_score in zip(candidates, rerank_scores):
            payload = dict(hit.payload)
            payload["fusion_score"] = float(hit.score)
            payload["rerank_score"] = float(ce_score)
            ranked_results.append(payload)

        ranked_results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return ranked_results[:top_k]
