"""Fit on training properties and historical mailing events only."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from population import features


def identify(data, package):
    scaled = (features(data) - package["mean"]) / package["scale"]
    distances = ((scaled[:, None] - package["centers"]) ** 2).sum(axis=2)
    parent = 2 * distances.argmin(axis=1) + data["absentee"]
    tier = (data["value"][:, None] > package["cuts"][parent]).sum(axis=1)
    return parent, 3 * parent + tier


def estimates(group, outcomes, size, prior, weight=50):
    count = np.bincount(group, minlength=size)
    total = np.bincount(group, weights=outcomes, minlength=size)
    return (total + weight * prior) / (count + weight)


def fit(data, mail, outcomes, seed, clusters=6, weight=50):
    if weight <= 0 or clusters < 2:
        raise ValueError("Use positive smoothing and at least two clusters")
    if len(mail) != len(outcomes) or not len(mail) or not np.isfinite(outcomes).all():
        raise ValueError("Each historical mailing requires a finite outcome")
    matrix = features(data)
    scaler = StandardScaler().fit(matrix)
    scaled = scaler.transform(matrix)
    model = KMeans(n_clusters=clusters, n_init=10, random_state=seed).fit(scaled)
    parent = 2 * model.labels_ + data["absentee"]
    value = data["value"]
    cuts = np.array([np.quantile(value[parent == group] if (parent == group).any()
                                 else value, [1/3, 2/3]) for group in range(2 * clusters)])
    package = dict(mean=scaler.mean_, scale=scaler.scale_,
                   centers=model.cluster_centers_, cuts=cuts)
    parent, child = identify(data, package)
    base = estimates(parent[mail], outcomes, 2 * clusters, outcomes.mean(), weight)
    package["scores"] = estimates(child[mail], outcomes, 6 * clusters, np.repeat(base, 3), weight)
    return package
