"""Run from the repository root with python pipeline.py train, score or all."""
import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from campaign import allocate, candidates
from population import features, population
from segmentation import fit


MODEL_VERSION = 2
FEATURES = ("log_value", "paid", "equity", "log_tenure", "missing_tenure", "age")


def drift(data, package):
    shifts = (features(data).mean(axis=0) - package["mean"]) / package["scale"]
    if not np.isfinite(shifts).all():
        raise ValueError("Scoring inputs produced non-finite features")
    return dict(zip(FEATURES, shifts.round(4).tolist()))


def training_key(config, market):
    return json.dumps([MODEL_VERSION, market, config["seed"], config["owners_per_split"],
                       config["markets"][market]["value_scale"]])


def train(config, output):
    for market in config["markets"]:
        logging.info("Training %s, package version %d", market, MODEL_VERSION)
        data, mail, outcomes = population(config, market, True)
        package = fit(data, mail, outcomes, config["seed"])
        np.savez(output / f"{market}.npz", key=training_key(config, market), **package)


def score(config, output):
    pools = {policy: {} for policy in ("segments", "equity", "value", "random")}
    shifts = {}
    markets = {}
    for market in config["markets"]:
        data, expected = population(config, market, False)
        markets[market] = data, expected
        with np.load(output / f"{market}.npz", allow_pickle=False) as package:
            if "key" not in package or package["key"].item() != training_key(config, market):
                raise ValueError("Population settings changed. Run python pipeline.py train")
            shifts[market] = drift(data, package)
            logging.info("%s: maximum absolute standardized shift %.3f", market,
                         max(map(abs, shifts[market].values())))
            for policy, pool in pools.items():
                pool[market] = candidates(data, package, config, policy)

    (output / "drift.json").write_text(json.dumps(shifts, indent=2) + "\n")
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
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("Use an unsigned 32-bit integer seed")
    if type(config["owners_per_split"]) is not int or config["owners_per_split"] < 6:
        raise ValueError("At least six owners required per split")
    for market in config["markets"].values():
        if type(market["value_scale"]) is not int or market["value_scale"] <= 0:
            raise ValueError("Market values must be positive integers")
    if any(type(value) not in (int, float) or not np.isfinite(value)
           for value in config["priority_thresholds"]):
        raise ValueError("Invalid priority threshold")
    amounts = [config["budget"], config["cost"], config["max_touches"],
               *(market["limit"] for market in config["markets"].values())]
    if any(type(value) is not int or value <= 0 for value in amounts):
        raise ValueError("Use positive whole dollars and positive integer limits")
    if type(config["cooldown_days"]) is not int or config["cooldown_days"] < 0 or not config["markets"]:
        raise ValueError("Check campaign settings")
    if sorted(set(config["priority_thresholds"])) != config["priority_thresholds"]:
        raise ValueError("Priority thresholds must increase")
    if not all(name.isalpha() for name in config["markets"]):
        raise ValueError("Use alphabetic market names")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "score", "all"], default="all", nargs="?")
    stage = parser.parse_args().stage
    settings = json.loads(Path("config.json").read_text())
    try:
        validate(settings)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(f"Invalid config.json: {error}")
    folder = Path("output")
    folder.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        if stage != "score":
            train(settings, folder)
        if stage != "train":
            try:
                report = json.dumps(score(settings, folder), indent=2)
            except (FileNotFoundError, ValueError) as error:
                parser.error(f"{error}. Check settings and run python pipeline.py train")
            (folder / "evaluation.json").write_text(report + "\n")
            print(report)
