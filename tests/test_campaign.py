import hashlib
import json
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from campaign import DATA, MODEL, ROOT, features, load_model, predict
from train import choose_threshold, evaluate, split_campaigns


class CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_model()
        cls.raw = pd.read_csv(DATA)
        cls.training, cls.validation, cls.test_data = split_campaigns(cls.raw)

    def test_data_contract(self):
        report = json.loads(MODEL.with_suffix(".json").read_text())
        self.assertEqual(report, self.bundle["report"])
        self.assertEqual(report["source_sha256"], hashlib.sha256(DATA.read_bytes()).hexdigest())
        self.assertLess(self.training.deadline.max(), self.validation.launched.min())
        self.assertLess(self.validation.deadline.max(), self.test_data.launched.min())
        self.assertTrue(self.test_data.launched.str.startswith("2017-").all())
        self.assertEqual(report["rows"], list(map(len, [self.training, self.validation, self.test_data])))

    def test_validation_threshold_and_test_predictions(self):
        scores = self.bundle["pipeline"].predict_proba(features(self.validation))[:, 1]
        threshold = choose_threshold(self.validation.target, scores)
        self.assertAlmostEqual(threshold, self.bundle["threshold"])
        results = predict(self.bundle, self.test_data.fillna({"name": "Untitled"}))
        original = self.bundle["pipeline"].predict_proba(features(self.test_data))[:, 1]
        named = self.test_data.name.fillna("").str.strip().ne("").values
        np.testing.assert_allclose(results.score.values[named], original[named])
        metrics = evaluate(self.test_data.target, original, threshold)
        self.assertEqual(metrics["confusion_matrix"], self.bundle["report"]["combined"]["confusion_matrix"])

    def test_calendar_and_unknown_category(self):
        row = self.raw.iloc[:1].assign(launched="2015-01-01 23:30:00", deadline="2015-01-02",
                                       category="Unseen", country='N,0"')
        clean = features(row)
        self.assertEqual(clean.duration.iloc[0], 1)
        self.assertEqual(clean.country.iloc[0], "Unknown")
        self.assertTrue(predict(self.bundle, row).score.between(0, 1).all())
        for invalid in [row.assign(goal=0), row.assign(name=" "), row.assign(deadline="2015-01-01")]:
            with self.assertRaises(ValueError):
                predict(self.bundle, invalid)

    def test_no_outcome_features(self):
        row = self.raw.head(2)
        altered = row.assign(backers=999, pledged=0, state="failed", usd_goal_real=5)
        pd.testing.assert_frame_equal(features(row), features(altered))

    def test_planner(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        app.selectbox[0].select("Music").run()
        app.selectbox(key="country").select("GB").run()
        self.assertIn("GBP", app.number_input(key="goal").label)
        app.number_input(key="goal").set_value(8000).run()
        self.assertFalse(app.exception)
        app.text_input[0].set_value(" ").run()
        self.assertTrue(app.warning)


if __name__ == "__main__":
    unittest.main()
