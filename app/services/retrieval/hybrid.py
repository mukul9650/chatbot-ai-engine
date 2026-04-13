"""Hybrid retrieval: Reciprocal Rank Fusion (RRF) + Maximal Marginal Relevance (MMR).

RRF merges ranked lists from different retrieval methods (semantic + keyword)
into a single ranked list without needing score normalization.

MMR diversifies results so that semantically similar chunks don't dominate
the context window.
"""

import math
from app.config import settings


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors. Pure Python for portability."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def reciprocal_rank_fusion(
    *ranked_lists: list,
    k: int | None = None,
    id_fn=None,
) -> list:
    """Merge multiple ranked lists using Reciprocal Rank Fusion.

    Each list contains ScoredChunk objects. Items are identified by chunk.id.
    Returns a unified list sorted by RRF score (descending).

    Args:
        *ranked_lists: One or more ranked lists of ScoredChunk.
        k: RRF constant (default from settings). Higher k reduces impact of rank.
        id_fn: Function to extract unique ID from a ScoredChunk. Default: sc.chunk.id
    """
    rrf_k = k if k is not None else settings.rrf_k
    if id_fn is None:
        id_fn = lambda sc: sc.chunk.id

    scores: dict[str, float] = {}
    items: dict[str, object] = {}

    for ranked_list in ranked_lists:
        for rank, sc in enumerate(ranked_list):
            chunk_id = id_fn(sc)
            rrf_score = 1.0 / (rrf_k + rank + 1)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + rrf_score
            if chunk_id not in items:
                items[chunk_id] = sc

    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [items[cid] for cid in sorted_ids]


def mmr_rerank(
    query_embedding: list[float],
    scored_chunks: list,
    top_n: int | None = None,
    lambda_param: float | None = None,
) -> list:
    """Maximal Marginal Relevance: balance relevance and diversity.

    Iteratively selects chunks that are relevant to the query but dissimilar
    to already-selected chunks, preventing redundancy in the context.

    Args:
        query_embedding: The query's embedding vector.
        scored_chunks: List of ScoredChunk with .chunk.embedding available.
        top_n: Number of chunks to return.
        lambda_param: Trade-off. 1.0 = pure relevance, 0.0 = pure diversity.
    """
    if not settings.mmr_enabled:
        n = top_n or settings.retrieval_final_k
        return scored_chunks[:n]

    n = top_n or settings.retrieval_final_k
    lam = lambda_param if lambda_param is not None else settings.mmr_lambda

    if len(scored_chunks) <= n:
        return list(scored_chunks)

    candidates = list(scored_chunks)
    selected: list = []
    selected_embeddings: list[list[float]] = []

    for _ in range(n):
        if not candidates:
            break

        best_score = -float("inf")
        best_idx = 0

        for i, sc in enumerate(candidates):
            emb = sc.chunk.embedding
            if emb is None:
                relevance = sc.similarity
            else:
                relevance = _cosine_similarity(query_embedding, emb)

            max_sim_to_selected = 0.0
            if selected_embeddings and emb is not None:
                max_sim_to_selected = max(
                    _cosine_similarity(emb, sel_emb)
                    for sel_emb in selected_embeddings
                )

            mmr_score = lam * relevance - (1 - lam) * max_sim_to_selected
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = i

        chosen = candidates.pop(best_idx)
        selected.append(chosen)
        if chosen.chunk.embedding is not None:
            selected_embeddings.append(chosen.chunk.embedding)

    return selected


def deduplicate_chunks(scored_chunks: list, similarity_threshold: float = 0.95) -> list:
    """Remove near-duplicate chunks based on content similarity."""
    if not scored_chunks:
        return []

    seen_content: list[str] = []
    unique: list = []

    for sc in scored_chunks:
        content = sc.chunk.content.strip().lower()
        is_dup = False
        for seen in seen_content:
            shorter, longer = (content, seen) if len(content) <= len(seen) else (seen, content)
            if shorter in longer:
                is_dup = True
                break
            overlap = len(set(shorter.split()) & set(longer.split()))
            total = max(len(set(shorter.split())), 1)
            if overlap / total > similarity_threshold:
                is_dup = True
                break

        if not is_dup:
            unique.append(sc)
            seen_content.append(content)

    return unique
