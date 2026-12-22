"""Run from the repository root with python pipeline.py train, score or all."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from campaign import allocate, candidates
from population import population
from segmentation import fit


def training_key(config, market):
    return json.dumps([1, market, config["seed"], config["owners_per_split"],
                       config["markets"][market]["value_scale"]])


def train(config, output):
    for market in config["markets"]:
        data, mail, outcomes = population(config, market, True)
        package = fit(data, mail, outcomes, config["seed"])
        np.savez(output / f"{market}.npz", key=training_key(config, market), **package)


def score(config, output):
    pools = {policy: {} for policy in ("segments", "equity", "random")}
    markets = {}
    for market in config["markets"]:
        data, expected = population(config, market, False)
        markets[market] = data, expected
        with np.load(output / f"{market}.npz", allow_pickle=False) as package:
            if package["key"].item() != training_key(config, market):
                raise ValueError("Population settings changed. Run python pipeline.py train")
            for policy, pool in pools.items():
                pool[market] = candidates(data, package, config, policy)

    results = []
    for budget in (config["budget"] // 2, config["budget"], config["budget"] * 2):
        for policy, pool in pools.items():
            picks = allocate(pool, dict(config, budget=budget))
            gross = sum(markets[market][1][row] for _, _, market, row in picks)
            spend = len(picks) * config["cost"]
            results.append(dict(budget=budget, policy=policy, owners=len(picks),
                                spend=spend, expected_net=round(float(gross - spend), 2)))
            if policy == "segments" and budget == config["budget"]:
                export(picks, markets, output)
    return results


def export(picks, markets, output):
    with (output / "campaign.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["market", "owner", "property", "campaign", "band", "margin_per_mail"])
        for band, score_value, market, row in picks:
            data, _ = markets[market]
            campaign = "follow-up" if data["touches"][row] else "first"
            writer.writerow([market, data["owner"][row], row, campaign, band, round(score_value, 4)])


def validate(config):
    amounts = [config["budget"], config["cost"], config["max_touches"],
               *(market["limit"] for market in config["markets"].values())]
    if any(type(value) is not int or value <= 0 for value in amounts):
        raise ValueError("Use positive whole dollars and positive integer limits")
    if config["cooldown_days"] < 0 or not config["markets"]:
        raise ValueError("Check campaign settings")
    if sorted(set(config["priority_thresholds"])) != config["priority_thresholds"]:
        raise ValueError("Priority thresholds must increase")
    if not all(name.isalpha() for name in config["markets"]):
        raise ValueError("Use alphabetic market names")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "score", "all"], default="all", nargs="?")
    stage = parser.parse_args().stage
    settings = json.loads(Path("config.json").read_text())
    validate(settings)
    folder = Path("output")
    folder.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        if stage != "score":
            train(settings, folder)
        if stage != "train":
            report = json.dumps(score(settings, folder), indent=2)
            (folder / "evaluation.json").write_text(report + "\n")
            print(report)
