"""Clustering: k-means on the vectors of the test split (docs/tasks/clustering.md)."""

import numpy as np

from mtseb.datasets import LabelledData
from mtseb.pipelines._embed import Embed
from mtseb.pipelines._windows import unit_rows

CLUSTERING_SEEDS = tuple(range(10))


def score_clustering(vectors: np.ndarray, labels: np.ndarray) -> dict[str, float | list[float]]:
    """Cluster L2-normalized vectors with k-means (k = number of classes), once per seed.

    Returns
    -------
    dict
        ``v_measure`` (main score) and ``ari``, each the mean over the 10 seeds, plus the
        per-seed values.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, v_measure_score

    normalized = unit_rows(vectors)
    n_clusters = len(np.unique(labels))
    v_measures, aris = [], []
    for seed in CLUSTERING_SEEDS:
        model = KMeans(n_clusters=n_clusters, n_init=1, random_state=seed)  # pyright: ignore[reportArgumentType]
        predicted = model.fit_predict(normalized)
        v_measures.append(float(v_measure_score(labels, predicted)))
        aris.append(float(adjusted_rand_score(labels, predicted)))
    return {
        "v_measure": float(np.mean(v_measures)),
        "ari": float(np.mean(aris)),
        "v_measure_per_seed": v_measures,
        "ari_per_seed": aris,
    }


def run_clustering(data: LabelledData, embed: Embed) -> dict[str, object]:
    """Encode the test split only and score k-means against its labels."""
    return dict(score_clustering(embed("test", data.x_test), data.y_test))
