import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from campaign import allocate, candidates
from pipeline import score, train, validate
from population import population
from segmentation import estimates
from research import trial


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("config.json").read_text())

    def test_repeated_mail_and_zero_outcomes(self):
        estimate = estimates([0, 0, 0], [0, 30, 0], 2, 10)
        np.testing.assert_allclose(estimate, [10, 10])

    def test_eligibility_before_deduplication(self):
        data = dict(owner=[1, 1, 1, 2, 3, 4], equity=[.4, .7, .9, .8, .9, .2],
                    region_ok=[1, 1, 0, 1, 1, 1], touches=[0, 0, 0, 4, 1, 1],
                    days=[0, 0, 0, 80, 59, 60], tie=range(6))
        picks = candidates({key: np.array(value) for key, value in data.items()},
                           None, self.config, "equity")
        self.assertEqual([row for _, row, _ in picks], [1, 5])

    def test_constraints(self):
        self.config["markets"]["Grove"]["limit"] = 1
        pool = {"Grove": [(30, 1, 2), (40, 2, 2)], "Harbor": [(20, 3, 1)]}
        self.assertEqual(len(allocate(pool, self.config)), 2)
        self.assertEqual(allocate(pool, dict(self.config, budget=23)), [(2, 40, "Grove", 2)])
        self.assertEqual(allocate(pool, dict(self.config, budget=11)), [])
        with self.assertRaises(ValueError):
            validate(dict(self.config, cost=0))

    def test_saved_models_and_repeatability(self):
        config = dict(self.config, owners_per_split=800, budget=1200)
        historical, _, _ = population(config, "Grove", True)
        future, _ = population(config, "Grove", False)
        self.assertFalse(set(historical["owner"]) & set(future["owner"]))
        with tempfile.TemporaryDirectory() as folder, threadpool_limits(limits=1):
            output = Path(folder)
            train(config, output)
            results = score(config, output)
            self.assertEqual(results, score(config, output))
            with self.assertRaisesRegex(ValueError, "Population"):
                score(dict(config, seed=999), output)
            self.assertEqual([result["owners"] for result in results], [50]*4 + [100]*4 + [200]*4)
            with (output / "campaign.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len({(row["market"], row["owner"]) for row in rows}), 100)

    def test_shift_and_negative_control(self):
        with threadpool_limits(limits=1):
            result = trial(dict(self.config, owners_per_split=800, budget=1200))
        for policy in ("random", "value", "equity"):
            self.assertEqual(result[f"flat vs {policy}"], 0)
        self.assertGreater(result["repricing log value shift"], .4)

    def test_invalid_configuration(self):
        for change in (dict(seed=-1), dict(owners_per_split=3), dict(cooldown_days=-1),
                       dict(priority_thresholds=[30, 15]), dict(priority_thresholds=[np.nan])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(dict(self.config, **change))
