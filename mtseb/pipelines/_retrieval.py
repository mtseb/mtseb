"""Retrieval: find a window's partner among the windows of all series (docs/tasks/retrieval.md).

Up to 1000 series with at least 3 x 512 points are drawn (seed 0). From each series a query
window of 512 points is drawn, with two targets:

- Identity: another window of the same series that overlaps neither the query nor the
  window after it.
- Continuation: the window right after the query.

Each query is ranked against the targets of all drawn series by cosine similarity. Ties
count against the model, so a model that gives every window the same vector scores at chance.
"""

import numpy as np

from mtseb.datasets import RetrievalSeries
from mtseb.pipelines._embed import Embed
from mtseb.pipelines._windows import unit_rows

WINDOW = 512
MAX_SERIES = 1000
SEED = 0


def ranks_of_targets(queries: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return, for query i, the rank of target i among all targets (1 = best, ties count against).

    Examples
    --------
    >>> ranks_of_targets(np.eye(3), np.eye(3))
    array([1, 1, 1])
    >>> ranks_of_targets(np.ones((2, 2)), np.ones((2, 2)))
    array([2, 2])
    """
    similarity = unit_rows(queries) @ unit_rows(targets).T
    own = np.diag(similarity)[:, np.newaxis]
    return (similarity >= own).sum(axis=1)


def score_ranks(ranks: np.ndarray) -> dict[str, float]:
    """Return nDCG@10 (one relevant target per query), Recall@1, Recall@10 and MRR."""
    gains = np.where(ranks <= 10, 1.0 / np.log2(ranks + 1), 0.0)
    return {
        "ndcg_at_10": float(gains.mean()),
        "recall_at_1": float((ranks <= 1).mean()),
        "recall_at_10": float((ranks <= 10).mean()),
        "mrr": float((1.0 / ranks).mean()),
    }


def draw_windows(lengths: list[int], generator: np.random.Generator) -> np.ndarray:
    """Draw (query start, identity target start) per series; continuation = query + 512.

    The query is drawn only where the series leaves room for a non-overlapping identity
    target, so every series of at least 3 x 512 points gets one.
    """
    positions = []
    for length in lengths:
        candidates = np.arange(0, length - 2 * WINDOW + 1)
        has_room = (candidates >= WINDOW) | (candidates + 3 * WINDOW <= length)
        query = int(generator.choice(candidates[has_room]))
        left = np.arange(0, max(0, query - WINDOW + 1))
        right = np.arange(query + 2 * WINDOW, length - WINDOW + 1)
        positions.append((query, int(generator.choice(np.concatenate([left, right])))))
    return np.array(positions)


def run_retrieval(data: RetrievalSeries, embed: Embed) -> dict[str, object]:
    """Score Identity and Continuation retrieval; the main score is Identity nDCG@10."""
    generator = np.random.default_rng(SEED)
    eligible = [index for index, values in enumerate(data.values) if values.shape[1] >= 3 * WINDOW]
    chosen = np.sort(generator.choice(eligible, size=min(MAX_SERIES, len(eligible)), replace=False))
    series = [data.values[index] for index in chosen]
    positions = draw_windows([values.shape[1] for values in series], generator)
    queries = np.stack(
        [
            values[:, query : query + WINDOW]
            for values, (query, _) in zip(series, positions, strict=True)
        ]
    )
    nexts = np.stack(
        [
            values[:, query + WINDOW : query + 2 * WINDOW]
            for values, (query, _) in zip(series, positions, strict=True)
        ]
    )
    others = np.stack(
        [
            values[:, other : other + WINDOW]
            for values, (_, other) in zip(series, positions, strict=True)
        ]
    )
    query_vectors = embed("queries", queries)
    identity = score_ranks(ranks_of_targets(query_vectors, embed("identity", others)))
    continuation = score_ranks(ranks_of_targets(query_vectors, embed("continuation", nexts)))
    return {
        "ndcg_at_10": identity["ndcg_at_10"],
        "identity": identity,
        "continuation": continuation,
        "n_series": len(series),
        "n_eligible": len(eligible),
    }
