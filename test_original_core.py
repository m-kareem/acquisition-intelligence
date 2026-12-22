import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from original_core import demo, scoring, training


class SourceEditionTests(unittest.TestCase):
    def test_training_and_scoring_features_agree(self):
        raw = pd.DataFrame(dict(Currentavmvalue=[100, 200], EquityPercent=[100, 35],
                                LOO=[np.nan, 8], Age=[120, np.nan], FinalOwnerType=["AO", "OO"]))
        trained = training.normalize_features(training.engineer_features(raw), demo.FEATURES)
        scored = scoring.build_scoring_features(raw)
        np.testing.assert_allclose(trained, scored[demo.FEATURES])

    def test_training_and_scoring_agree_at_median(self):
        mail = pd.DataFrame(dict(cluster=[0]*6, is_AO=[0]*6, Currentavmvalue=[1, 2, 3, 3, 4, 5]))
        acquired = mail.iloc[[0, 4]].assign(**{"Gross Margin": [60, 30]})
        groups = training.compute_cluster_roi(mail, acquired)
        self.assertEqual(groups.iloc[0]["ROI"], 15)
        split, deals, bins = training.assign_subcluster(
            mail, acquired, groups, minimum_conversions=2, minimum_mail=6)
        roi = training.compute_subcluster_roi(split, deals).set_index("sub_cluster")
        self.assertEqual(roi.loc["0_OO_lowAVM", "mail_count"], 4)
        package = dict(avm_bins=bins, priority_mapping={"0_OO_lowAVM": 1, "0_OO_highAVM": 2})
        scored = scoring.apply_avm_segmentation(mail.assign(cluster_number=0, owneroccupied=1), package)
        ranked = scoring.apply_priority_mapping(scored, package)
        self.assertEqual(ranked["priority_rank"].tolist(), [1, 1, 1, 1, 2, 2])

    def test_empty_and_sparse_segments(self):
        mail = pd.DataFrame(dict(cluster=[0, 1], is_AO=[1, 0], Currentavmvalue=[1, 2]))
        acquired = mail.iloc[:0].assign(**{"Gross Margin": 0})
        groups = training.compute_cluster_roi(mail, acquired)
        split, _, bins = training.assign_subcluster(
            mail, acquired, groups, minimum_conversions=1, minimum_mail=2)
        self.assertFalse(bins)
        self.assertEqual(split["sub_cluster"].tolist(), ["0_AO", "1_OO"])
        self.assertEqual(groups["ROI"].sum(), 0)

    def test_owner_priority_and_cap(self):
        raw = pd.DataFrame(dict(OwnerID=[2, 2, 3], FinalPriorityRank=[3, 1, 2]))
        picks, snapshot = scoring.apply_owner_priority_dedupe(raw)
        self.assertEqual(len(snapshot), 3)
        self.assertEqual(picks["FinalPriorityRank"].tolist(), [1, 2])
        self.assertTrue(scoring.apply_budget_limits(picks, 0).empty)

    def test_synthetic_campaign(self):
        config = json.loads(Path("config.json").read_text())
        config.update(owners_per_split=1600, budget=2400)
        config["markets"]["Harbor"]["limit"] = 30
        with tempfile.TemporaryDirectory() as folder:
            rows = demo.run(config, Path(folder))
            self.assertEqual(len(rows), 200)
            self.assertFalse(rows.duplicated(["market", "OwnerID"]).any())
            self.assertLessEqual((rows.market == "Harbor").sum(), 30)
            self.assertTrue(rows.FinalPriorityRank.is_monotonic_increasing)
