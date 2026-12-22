"""Eligible properties become a single budgeted list of synthetic owners."""
import numpy as np

from segmentation import identify


def candidates(data, package, config, policy):
    eligible = (data["region_ok"] & (data["touches"] < config["max_touches"])
                & ((data["touches"] == 0) | (data["days"] >= config["cooldown_days"])))
    rows = np.flatnonzero(eligible)
    if policy == "segments":
        _, groups = identify(data, package)
        scores = package["scores"][groups]
        bands = np.searchsorted(config["priority_thresholds"], scores, side="right")
    elif policy in ("equity", "value"):
        scores = data[policy]
        bands = np.zeros(len(scores))
    elif policy == "random":
        scores = np.zeros(len(eligible))
        bands = scores
    else:
        raise ValueError(policy)
    order = np.lexsort((data["tie"][rows], -scores[rows], -bands[rows]))
    ranked = rows[order]
    _, first = np.unique(data["owner"][ranked], return_index=True)
    picks = ranked[np.sort(first)]
    if policy == "random":
        scores = data["lottery"][picks]
        return [(float(score), int(row), 0) for score, row in zip(scores, picks)]
    return [(float(scores[row]), int(row), int(bands[row])) for row in picks]


def allocate(pool, config):
    capacity = config["budget"] // config["cost"]
    if capacity < 0:
        raise ValueError("Negative capacity")
    limited = []
    for market, ranking in pool.items():
        limit = config["markets"][market]["limit"]
        best = sorted(ranking, key=lambda item: (-item[2], -item[0]))[:limit]
        limited.extend((band, score, market, row) for score, row, band in best)
    return sorted(limited, key=lambda item: (-item[0], -item[1]))[:capacity]
