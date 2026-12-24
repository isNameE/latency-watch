import unittest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal
from experiment import ALPHA, budget_curve, evaluate, make_data, normal_scores, split


class LatencyExperimentTests(unittest.TestCase):
    def test_seed_and_time_order(self):
        data = make_data()
        assert_frame_equal(data, make_data())
        train, cal, test = split(data)
        self.assertLess(train.timestamp.max(), cal.timestamp.min())
        self.assertLess(cal.timestamp.max(), test.timestamp.min())

    def test_test_labels_never_set_thresholds_or_scores(self):
        train, cal, test = split(make_data())
        thresholds, scores = normal_scores(train, cal, test)
        altered = test.assign(is_spike=~test.is_spike)
        other_thresholds, other_scores = normal_scores(train, cal, altered)
        self.assertEqual(thresholds, other_thresholds)
        for key in scores:
            assert_allclose(scores[key], other_scores[key])

    def test_both_detectors_report_valid_metrics(self):
        metrics, out = evaluate(*split(make_data()))
        self.assertEqual(set(metrics.index), {"global_mad", "load_residual"})
        self.assertTrue(metrics.drop(columns="threshold").apply(lambda col: col.between(0, 1)).all().all())
        self.assertTrue(out.is_spike.any())


class AlertBudgetTests(unittest.TestCase):
    def setUp(self):
        self.train, self.cal, self.test = split(make_data())

    def test_reference_budget_matches_default_evaluation(self):
        metrics, flags = evaluate(self.train, self.cal, self.test)
        table = budget_curve(self.train, self.cal, self.test, [ALPHA]).set_index("method")
        for method, item in table.iterrows():
            actual = flags.is_spike
            flag = flags[method + "_flag"]
            self.assertEqual(item.true_alerts, (actual & flag).sum())
            self.assertEqual(item.false_alerts, (~actual & flag).sum())
            self.assertEqual(item.missed, (actual & ~flag).sum())
            self.assertAlmostEqual(item.threshold, metrics.loc[method, "threshold"])
            self.assertAlmostEqual(item.false_alarm_rate, metrics.loc[method, "false_alarm_rate"])

    def test_thresholds_use_only_calibration(self):
        cuts = budget_curve(self.train, self.cal, self.test)
        changed = self.test.assign(is_spike=~self.test.is_spike, latency_ms=9900.)
        new = budget_curve(self.train, self.cal, changed)
        assert_allclose(cuts.threshold, new.threshold)

    def test_more_permissive_limits_cannot_reduce_number_of_alerts(self):
        for _, grp in budget_curve(self.train, self.cal, self.test).groupby("method"):
            self.assertTrue(grp.threshold.is_monotonic_decreasing)
            self.assertTrue(grp.true_alerts.is_monotonic_increasing)
            self.assertTrue(grp.false_alerts.is_monotonic_increasing)

    def test_no_spikes_and_no_normal_points_have_undefined_rates(self):
        for value, key in [(False, "recall"), (True, "false_alarm_rate")]:
            result = budget_curve(self.train, self.cal, self.test.assign(is_spike=value))
            self.assertTrue(result[key].isna().all())

    def test_invalid_budget_rejected(self):
        for invalid in [0., 1., float("nan"), -.1]:
            with self.subTest(budget=invalid), self.assertRaises(ValueError):
                budget_curve(self.train, self.cal, self.test, [invalid])


if __name__ == "__main__":
    unittest.main()
