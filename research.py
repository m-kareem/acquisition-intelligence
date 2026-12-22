"""Paired stress tests. Each seed is one independent fictional Harbor history."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from campaign import allocate, candidates
from pipeline import drift
from population import population
from segmentation import fit, identify


def per_contact(data, expected, package, config, policy):
    pool = candidates(data, package, config, policy)
    picks = allocate({"Harbor": pool}, config)
    rows = [row for _, _, _, row in picks]
    if len(rows) != config["budget"] // config["cost"]:
        raise ValueError("Insufficient owners for matched spend")
    return expected[rows].mean() - config["cost"]


def trial(config):
    seed = config["seed"]
    history, mail, outcome = population(config, "Harbor", True)
    baseline = fit(history, mail, outcome, seed)
    results = {}
    for period, scenario in enumerate(("base", "repricing", "equity_only", "flat"), 1):
        data, expected = population(config, "Harbor", False, period=period, scenario=scenario)

        def evaluate(package, policy="segments"):
            return per_contact(data, expected, package, config, policy)

        net = evaluate(baseline)
        for policy in ("equity", "value", "random"):
            results[f"{scenario} vs {policy}"] = net - evaluate(None, policy)
        results[f"{scenario} log value shift"] = drift(data, baseline)["log_value"]
        if scenario == "repricing":
            recent = population(config, "Harbor", True, period=1, scenario="repricing")
            refreshed = fit(*recent, seed)
            results["repriced refit vs frozen"] = evaluate(refreshed) - net
            results["repriced refit vs value"] = evaluate(refreshed) - evaluate(None, "value")
        if scenario != "base":
            continue
        for clusters, weight in ((4, 50), (8, 50), (6, 5), (6, 200)):
            alternative = fit(history, mail, outcome, seed, clusters, weight)
            results[f"k={clusters} prior={weight} vs default"] = evaluate(alternative) - net

        other, events, returns = population(config, "Harbor", True, period=1)
        refit = fit(other, events, returns, seed + 1)
        results["refit ARI"] = adjusted_rand_score(
            identify(data, baseline)[0] // 2, identify(data, refit)[0] // 2)
    return results


def summarize(values):
    mean = np.mean(values)
    radius = t.ppf(.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
    return [round(float(value), 3) for value in (mean, mean - radius, mean + radius)]


def run(repeats=30):
    config = json.loads(Path("config.json").read_text())
    config.update(owners_per_split=4000, budget=12000, cost=12)
    with threadpool_limits(limits=1):
        trials = [trial(dict(config, seed=config["seed"] + index)) for index in range(repeats)]
    return {name: summarize([sample[name] for sample in trials]) for name in trials[0]}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
