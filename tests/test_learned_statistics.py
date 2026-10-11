"""Independent paired block sampling and original-unit scoring gates."""
import unittest
import numpy as np
from crypto_predictor.learned_eval import event_scores, moving_block_bootstrap


class LearnedStatisticsGates(unittest.TestCase):
    def test_independent_exact_pinball_interval_arithmetic(self):
        values = event_scores(np.array([0., 2.]), np.array([0., 0.]), np.array([-1., -1.]), np.array([1., 1.]))
        np.testing.assert_allclose(values[:, 0], [0, 2])
        np.testing.assert_allclose(values[:, 1:4], [[.1, 0, .1], [.3, 1, .9]])
        np.testing.assert_allclose(values[:, 4], [.2/3, 2.2/3])
        np.testing.assert_allclose(values[:, 5], [2, 12])
        np.testing.assert_allclose(values[:, 6], [1, 0])
        np.testing.assert_allclose(values[:, 7], [2, 2])

    def test_calendar_gaps_and_all_comparisons_share_one_draw(self):
        # A deliberate 11-hour outage must remain a gap on the calendar.
        grid = np.arange(900)
        selected = np.delete(grid, np.arange(400, 411))
        values = np.stack([selected.astype(float), -selected.astype(float)], axis=1)
        times = 1735689660 + selected*3600
        actual = moving_block_bootstrap(values, times, draws=1000)
        self.assertEqual(actual['calendar_hours'], 900)
        self.assertEqual(actual['missing_calendar_hours'], 11)
        dense = np.full(900, np.nan)
        dense[selected] = selected
        rng = np.random.default_rng(2026)
        expected = []
        for _ in range(1000):
            starts = rng.integers(0, 900-336+1, 3)
            draw = np.concatenate([np.arange(start, start+336) for start in starts])[:900]
            expected.append(np.nanmean(dense[draw]))
        ci = np.quantile(expected, [.025, .975])
        np.testing.assert_allclose(actual['ci95'][0], ci, atol=1e-12, rtol=0)
        np.testing.assert_allclose(actual['ci95'][1], [-ci[1], -ci[0]], atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
