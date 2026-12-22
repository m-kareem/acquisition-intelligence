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


def estimates(group, outcomes, size, prior):
    count = np.bincount(group, minlength=size)
    total = np.bincount(group, weights=outcomes, minlength=size)
    return (total + 50 * prior) / (count + 50)


def fit(data, mail, outcomes, seed):
    matrix = features(data)
    scaler = StandardScaler().fit(matrix)
    scaled = scaler.transform(matrix)
    model = KMeans(n_clusters=6, n_init=10, random_state=seed).fit(scaled)
    parent = 2 * model.labels_ + data["absentee"]
    value = data["value"]
    cuts = np.array([np.quantile(value[parent == group] if (parent == group).any()
                                 else value, [1/3, 2/3]) for group in range(12)])
    package = dict(mean=scaler.mean_, scale=scaler.scale_,
                   centers=model.cluster_centers_, cuts=cuts)
    parent, child = identify(data, package)
    base = estimates(parent[mail], outcomes, 12, outcomes.mean())
    package["scores"] = estimates(child[mail], outcomes, 36, np.repeat(base, 3))
    return package
