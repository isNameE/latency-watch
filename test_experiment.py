import unittest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal
from experiment import evaluate, make_data, normal_scores, split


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


if __name__ == "__main__":
    unittest.main()
