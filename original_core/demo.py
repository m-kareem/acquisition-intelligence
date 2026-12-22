"""New local adapter for the original notebook functions. No external data access."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from population import population
from . import scoring, training


FEATURES = [
    "Currentavmvalue_log", "is_fully_paid", "EquityPercent_cont",
    "LOO_log", "LOO_missing", "Age_capped",
]


def properties(data):
    return pd.DataFrame({
        "OwnerID": data["owner"],
        "PropertyID": np.arange(len(data["owner"])),
        "Currentavmvalue": data["value"],
        "EquityPercent": 100 * data["equity"],
        "LOO": data["tenure"],
        "Age": data["age"],
        "FinalOwnerType": np.where(data["absentee"], "AO", "OO"),
        "owneroccupied": (~data["absentee"]).astype(int),
        "tie": data["tie"],
    })


def train_market(config, market):
    data, rows, outcomes = population(config, market, True)
    mail = properties(data).iloc[rows].reset_index(drop=True)
    mail = training.engineer_features(mail)
    mail["AVM_bin"] = pd.qcut(mail["Currentavmvalue"], 10, duplicates="drop")
    sample = training.stratified_sample(mail, 12000, config["seed"])
    model, scaler = training.train_kmeans(sample, FEATURES, 6, config["seed"])
    mail = training.apply_model(mail, model, scaler, FEATURES)
    acquired = mail.loc[outcomes > 0].copy()
    acquired["Gross Margin"] = outcomes[outcomes > 0]
    parent = training.compute_cluster_roi(mail, acquired)
    mail, acquired, bins = training.assign_subcluster(
        mail, acquired, parent, minimum_conversions=15, minimum_mail=75
    )
    performance = training.compute_subcluster_roi(mail, acquired)
    thresholds = config["priority_thresholds"]
    bands = pd.DataFrame({
        "ROI_Min": [None, *thresholds],
        "ROI_Max": [*thresholds, None],
        "PriorityRank": range(len(thresholds) + 1, 0, -1),
    })
    ranked = training.assign_priority_bands(performance, bands)
    mapping = ranked.set_index("sub_cluster")["priority_rank"].astype(int).to_dict()
    package = dict(cluster_features=FEATURES, model=model, scaler=scaler,
                   avm_bins=bins, priority_mapping=mapping)
    return package, ranked


def score_market(config, market, package):
    data, _ = population(config, market, False)
    eligible = (data["region_ok"] & (data["touches"] < config["max_touches"])
                & ((data["touches"] == 0) | (data["days"] >= config["cooldown_days"])))
    frame = scoring.build_scoring_features(properties(data).loc[eligible])
    frame = scoring.apply_clustering(frame, package)
    frame = scoring.apply_avm_segmentation(frame, package)
    frame = scoring.apply_priority_mapping(frame, package)
    frame["FinalPriorityRank"] = frame["priority_rank"]
    owners, _ = scoring.apply_owner_priority_dedupe(frame.sort_values("tie"))
    ordered = owners.sort_values(["FinalPriorityRank", "tie"])
    return scoring.apply_budget_limits(ordered, config["markets"][market]["limit"])


def run(config, folder):
    folder.mkdir(parents=True, exist_ok=True)
    selected = []
    with threadpool_limits(limits=1):
        for market in config["markets"]:
            package, performance = train_market(config, market)
            performance.to_csv(folder / f"{market}_segments.csv", index=False)
            contacts = score_market(config, market, package)
            selected.append(contacts.assign(market=market))
    combined = pd.concat(selected, ignore_index=True).sort_values(["FinalPriorityRank", "tie"])
    campaign = scoring.apply_budget_limits(combined, config["budget"] // config["cost"])
    columns = ["market", "OwnerID", "PropertyID", "FinalPriorityRank", "MailingRank"]
    campaign[columns].to_csv(folder / "campaign.csv", index=False)
    return campaign[columns]


if __name__ == "__main__":
    from pipeline import validate

    settings = json.loads(Path("config.json").read_text())
    validate(settings)
    result = run(settings, Path("output/original_core"))
    print(result.groupby("market").size().to_string())
    print("Synthetic contacts:", len(result))
