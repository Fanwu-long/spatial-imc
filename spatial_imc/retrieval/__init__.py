"""Global visual retrieval for scalable top-K image pair generation in SfM."""
from spatial_imc.retrieval.dinov2_retriever import (
    PairCandidate,
    VisualRetriever,
    select_topk_pairs,
)

__all__ = ["PairCandidate", "VisualRetriever", "select_topk_pairs"]
