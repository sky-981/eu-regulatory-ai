from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from uuid import UUID

from app.retrieval import SearchHit
from app.retrieval.dense import dense_search
from app.retrieval.lexical import lexical_search

RRF_K = 60
HYBRID_LIMIT = 20


@dataclass(frozen=True)
class RankedHit:
    rank: int
    score: float


@dataclass(frozen=True)
class HybridHit(SearchHit):
    dense: RankedHit | None
    lexical: RankedHit | None


def fuse_results(
    dense: list[SearchHit], lexical: list[SearchHit], limit: int = HYBRID_LIMIT
) -> list[HybridHit]:
    sources: dict[UUID, SearchHit] = {}
    rankings: list[dict[UUID, RankedHit]] = []
    for hits in (dense, lexical):
        ranks: dict[UUID, RankedHit] = {}
        for rank, hit in enumerate(hits, start=1):
            sources.setdefault(hit.chunk.id, hit)
            ranks.setdefault(hit.chunk.id, RankedHit(rank, hit.score))
        rankings.append(ranks)

    dense_ranks, lexical_ranks = rankings
    fused = []
    for chunk_id, hit in sources.items():
        dense_rank = dense_ranks.get(chunk_id)
        lexical_rank = lexical_ranks.get(chunk_id)
        score = sum(1 / (RRF_K + entry.rank) for entry in (dense_rank, lexical_rank) if entry)
        fused.append(HybridHit(hit.chunk, hit.filename, score, dense_rank, lexical_rank))
    return sorted(fused, key=lambda hit: (-hit.score, hit.chunk.id))[:limit]


def hybrid_search(query: str) -> list[HybridHit]:
    with ThreadPoolExecutor(max_workers=2) as workers:
        dense = workers.submit(dense_search, query, HYBRID_LIMIT)
        lexical = workers.submit(lexical_search, query, HYBRID_LIMIT)
        return fuse_results(dense.result(), lexical.result())
