"""Small synthetic correctness tests. No course data is accessed."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from assignment2 import (
    Config, Ranker, assemble_margins, correctness, make_pairs, paired_bootstrap,
    prepare_data, run_experiment, select_weights,
)


def fixture():
    rows = []
    for u in range(12):
        for t in range(6):
            item = f"book{(u * 2 + t) % 17}"
            if u == 0 and t == 5:
                item = "unseen_test_book"
            rows.append((f"user{u:02d}", item, 100 + t))
    return pd.DataFrame(rows[::-1], columns=["user", "item", "timestamp"])


class DataAndMetricTests(unittest.TestCase):
    def test_chronology_and_short_users(self):
        d = pd.concat([fixture(), pd.DataFrame([["short", "x", 0]],
                                              columns=["user", "item", "timestamp"])])
        train, val, test, audit = prepare_data(d)
        self.assertEqual((len(train), len(val), len(test)), (48, 12, 12))
        self.assertEqual(audit["excluded_short_history_users"], 1)
        self.assertLess(train.timestamp.max(), val.timestamp.min())
        self.assertLess(val.timestamp.max(), test.timestamp.min())
        self.assertNotIn("unseen_test_book", set(train.item))
        self.assertTrue(set(train._row).isdisjoint(test._row))

    def test_ties_dates_file_order(self):
        d = fixture()
        d["timestamp"] = "2020-01-01"
        train, val, test, audit = prepare_data(d)
        self.assertEqual(audit["tied_order_rows"], len(d))
        for user in test.user:
            original = d[d.user == user]
            self.assertEqual(test[test.user == user].item.iloc[0], original.item.iloc[-1])
        _, _, test_file, _ = prepare_data(d.drop(columns="timestamp"), "file")
        self.assertEqual(test.item.tolist(), test_file.item.tolist())

    def test_invalid_input_rejected(self):
        cases = [
            fixture().iloc[:0],
            fixture().drop(columns="item"),
            pd.concat([fixture(), fixture().iloc[[0]]]),
            fixture().assign(user=""),
            fixture().assign(timestamp=np.inf),
            fixture().assign(timestamp="not-a-date"),
        ]
        mixed = fixture()
        mixed.loc[0, "timestamp"] = np.nan
        cases.append(mixed)
        for case in cases:
            with self.subTest(shape=case.shape), self.assertRaises(ValueError):
                prepare_data(case)

    def test_candidates_are_unread_and_reproducible(self):
        train, val, _, _ = prepare_data(fixture())
        model = Ranker(train, Config())
        pairs, excluded = make_pairs(model, val, 2026)
        repeat, _ = make_pairs(model, val, 2026)
        pd.testing.assert_frame_equal(pairs, repeat)
        self.assertTrue(excluded.empty)
        for row in pairs.itertuples():
            negative = row.item_b if row.positive_is_a else row.item_a
            self.assertNotEqual(negative, row.target)
            self.assertNotIn(negative, set(train[train.user == row.user].item))
            self.assertIn(negative, set(train.item))

    def test_no_negative_candidate_fails_fast(self):
        train = pd.DataFrame({"user": ["u", "v"], "item": ["a", "b"]})
        target = pd.DataFrame({"user": ["u"], "item": ["b"]})
        with self.assertRaisesRegex(ValueError, "eligible negative"):
            make_pairs(Ranker(train, Config()), target, 1)

    def test_ties_symmetry_fallback_and_zero_weight(self):
        margin = np.array([2., -1., 0., 4.])
        labels = np.array([1, 0, 1, 0])
        np.testing.assert_equal(correctness(margin, labels), [1, 1, .5, 0])
        np.testing.assert_equal(correctness(-margin, 1-labels), correctness(margin, labels))
        scores = {"bpr": margin, "recent": -margin, "popularity": -np.ones(4)}
        output = assemble_margins(scores, np.array([0, 0, 1, 1], dtype=bool),
                                  {"bpr": 2., "recent": 1.}, {"recent": 0.}, False)
        np.testing.assert_equal(correctness(output["bpr"], labels),
                                correctness(output["hybrid"], labels))
        self.assertEqual(output["hybrid"][-1], -1)
        with self.assertRaises(ValueError):
            correctness([np.nan], [1])

    def test_weight_selection_and_bootstrap(self):
        scores = {"bpr": np.array([-1., 1.]), "recent": np.array([2., -2.]),
                  "popularity": np.array([0., 0.])}
        weights, _ = select_weights(scores, np.zeros(2, dtype=bool),
                                    {"bpr": 1., "recent": 1.}, [1, 0], Config())
        self.assertEqual(weights["recent"], 1.0)
        interval = paired_bootstrap(np.zeros(10), 50, 1)
        self.assertEqual((interval["delta_pp"], interval["ci95_low_pp"], interval["ci95_high_pp"]),
                         (0., 0., 0.))


class SyntheticIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="a2_synthetic_only_")
        cls.root = Path(cls.temporary.name)
        cls.data = cls.root / "synthetic.csv"
        cls.output = cls.root / "results"
        fixture().to_csv(cls.data, index=False)
        config = Config(factors=4, epochs=2, calibration_pairs=50, bootstrap=100, ablation=True)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.metrics = run_experiment(cls.data, cls.output, config,
                                         label="SYNTHETIC TEST DATA, NOT COURSE RESULTS")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_real_backend_and_table_mapping(self):
        table = pd.read_csv(self.output / "main_results.csv")
        self.assertEqual(len(table), 6)
        predictions = pd.read_csv(self.output / "test_predictions.csv")
        for row in table.itertuples():
            if row.model_key != "random":
                self.assertAlmostEqual(row.test_accuracy, predictions[f"{row.model_key}_correct"].mean())
        self.assertGreater(self.metrics["test"]["cold_target_fraction"], 0)
        self.assertEqual(self.metrics["status"], "complete")
        cold = predictions[predictions.cold_target == 1]
        self.assertTrue((cold.bpr_correct == cold.popularity_correct).all())
        self.assertTrue((cold.hybrid_correct == cold.popularity_correct).all())

    def test_report_never_retrains_or_opens_source_csv(self):
        from reporting import create_report
        self.data.rename(self.root / "hidden_synthetic.csv")
        try:
            with patch.object(Ranker, "fit", side_effect=AssertionError("Unexpected training")):
                with contextlib.redirect_stdout(io.StringIO()):
                    path = create_report(self.output)
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("<!DOCTYPE html>"))
            self.assertIn("data:image/png;base64,", text)
        finally:
            (self.root / "hidden_synthetic.csv").rename(self.data)

    def test_refuses_overwrite(self):
        with self.assertRaisesRegex(ValueError, "not empty"):
            run_experiment(self.data, self.output, Config())

    def test_notebook_export_with_synthetic_results_only(self):
        from export_notebook import export
        with contextlib.redirect_stdout(io.StringIO()):
            path = export(self.output, self.root / "export")
        self.assertTrue(path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>"))
        nb = json.loads((path.parent / "workbook_executed.ipynb").read_text(encoding="utf-8"))
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertTrue(all(c["execution_count"] is not None for c in code))
        self.assertFalse(any(o["output_type"] == "error" for c in code for o in c["outputs"]))


if __name__ == "__main__":
    unittest.main()
