"""Independent fictional markets. Only the evaluator sees expected margins."""
import numpy as np


def population(config, market, training, *, period=0, scenario="base"):
    count = config["owners_per_split"]
    seed = [config["seed"], *market.encode(), int(training)]
    if period:
        seed.append(period)
    rng = np.random.default_rng(seed)
    owner = np.repeat(np.arange(count) + count * (2 * period + int(training)),
                      1 + rng.binomial(1, .25, count))
    size = len(owner)
    value = rng.lognormal(np.log(config["markets"][market]["value_scale"]), .5, size)
    paid = rng.random(size) < .15
    equity = np.where(paid, 1., rng.beta(2, 2, size))
    tenure = rng.gamma(2, 5, size)
    age = rng.uniform(0, 140, size)
    absentee = rng.random(size) < .4
    probability = (.004 + .022 * (equity > .56) + .018 * (age > 60)
                   + .013 * (tenure > 10) + .006 * absentee)
    if scenario == "repricing":
        value *= 1.4
    margin = np.clip(value * .004, 200, 2400)
    if scenario == "equity_only":
        probability = .005 + .06 * equity
        margin = np.full(size, 800.)
    elif scenario == "flat":
        probability = np.full(size, .03)
        margin = np.full(size, 800.)
    elif scenario not in ("base", "repricing"):
        raise ValueError(scenario)
    tenure[rng.random(size) < .08] = np.nan
    touches = rng.integers(0, 5, count)
    days = rng.integers(1, 366, count)
    data = dict(owner=owner, value=value, equity=equity, tenure=tenure,
                age=age, absentee=absentee, region_ok=rng.random(size) > .08,
                touches=touches[owner % count], days=days[owner % count],
                tie=rng.random(size), lottery=rng.random(size))
    if training:
        mail = np.repeat(np.arange(size), rng.integers(1, 4, size))
        outcomes = rng.binomial(1, probability[mail]) * margin[mail]
        return data, mail, outcomes
    return data, probability * margin


def features(data):
    tenure = data["tenure"]
    return np.column_stack([
        np.log(data["value"]), data["equity"] == 1, data["equity"],
        np.log1p(np.nan_to_num(tenure)), np.isnan(tenure),
        np.minimum(data["age"], 100)
    ])
