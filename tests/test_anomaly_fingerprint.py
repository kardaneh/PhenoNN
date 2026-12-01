# Copyright 2026 CNRS
# Authors: Stefan Barbu, Kazem Ardaneh, Esteban Carlin
#
# This work is licensed under the Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# To view a copy of this license, visit
# http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Tests for the anomaly fingerprint.

Tiny synthetic tables and CSV files, no DATA and no GPU: the sums produced by
``anomaly_fingerprint`` must match a direct NumPy computation, and the PFT
label must follow the base declared by the prediction metadata.
"""

import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from analysis.diagnostics import anomaly_fingerprint as af


class TestAnomalyFingerprint(unittest.TestCase):
    def test_metrics_are_closed_form(self):
        obs = np.array([0.1, -0.2, 0.3, 0.05, -0.1, 0.2])
        pred = 0.5 * obs
        table = {
            "site_id": np.array(["s1", "s1", "s2", "s2", "s3", "s3"], dtype=object),
            "n": np.array([2.0, 2.0, 2.0]),
            "sum_o": np.zeros(3),
            "sum_o2": np.zeros(3),
            "sum_p": np.zeros(3),
            "sum_p2": np.zeros(3),
            "sum_op": np.zeros(3),
            "sum_sse_model": np.zeros(3),
        }
        # Build the sums the same way the accumulator does.
        groups = np.array([0, 0, 1, 1, 2, 2])
        for k in range(3):
            m = groups == k
            o, p = obs[m], pred[m]
            table["sum_o"][k] = o.sum()
            table["sum_o2"][k] = (o * o).sum()
            table["sum_p"][k] = p.sum()
            table["sum_p2"][k] = (p * p).sum()
            table["sum_op"][k] = (o * p).sum()
            table["sum_sse_model"][k] = ((o - p) ** 2).sum()

        out = af.metrics(table)
        sst = ((obs - obs.mean()) ** 2).sum()
        sse = ((obs - pred) ** 2).sum()
        self.assertAlmostEqual(out["r2"], 1.0 - sse / sst, places=10)
        self.assertAlmostEqual(out["rmse"], np.sqrt(sse / obs.size), places=10)
        self.assertAlmostEqual(out["pearson2"], 1.0, places=10)
        # p = 0.5 o is shrunk, so the oracle rescale must double it.
        self.assertAlmostEqual(out["oracle_scale"], 2.0, places=10)
        self.assertAlmostEqual(out["r2_oracle_rescale"], 1.0, places=10)
        self.assertAlmostEqual(out["pct_sites_beating_clim"], 100.0, places=6)

    def test_accumulator_on_csv(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "predictions.csv")
        pd.DataFrame(
            {
                "site_id": ["s1", "s1", "s2", "s2"],
                "obs_anom": [0.2, -0.2, 0.4, 0.0],
                "pred_anom": [0.1, -0.1, 0.2, 0.0],
                "lai_obs": [1.0, 1.0, 2.0, 2.0],
                "pft_dom": [9, 9, 11, 11],
                "purity": [0.6, 0.6, 0.5, 0.5],
                "bare_frac": [0.0, 0.0, 0.1, 0.1],
            }
        ).to_csv(path, index=False)

        table = af._site_accumulator(path, chunksize=3, pft_index_base=0)
        self.assertEqual(table["site_id"].tolist(), ["s1", "s2"])
        np.testing.assert_allclose(table["n"], [2, 2])
        np.testing.assert_allclose(table["sum_o"], [0.0, 0.4])
        np.testing.assert_allclose(table["sum_sse_model"], [0.02, 0.04])
        self.assertAlmostEqual(table["lai_mean"][1], 2.0)
        # pft_dom 9 (0-based) is ORCHIDEE PFT 10 in the stored table.
        self.assertAlmostEqual(table["pft_dom"][0], 10.0)

        out = af.metrics(table)
        self.assertGreater(out["r2"], 0.0)

    def test_pft_base_is_read_from_metadata(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "predictions.csv")
        pd.DataFrame(
            {
                "site_id": ["s1"],
                "obs_anom": [0.2],
                "pred_anom": [0.1],
                "pft_dom": [9],
            }
        ).to_csv(path, index=False)
        with open(os.path.join(tmp.name, "predict_metadata.json"), "w") as fh:
            json.dump({"pft_index_base": 1}, fh)

        self.assertEqual(af._pft_index_base(path, None), 1)
        self.assertEqual(af._pft_index_base(path, 0), 0)
        table = af._site_accumulator(path, chunksize=10, pft_index_base=1)
        # Already 1-based: the ORCHIDEE number is written unchanged.
        self.assertAlmostEqual(table["pft_dom"][0], 9.0)


if __name__ == "__main__":
    unittest.main()
