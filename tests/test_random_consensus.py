import unittest

import numpy as np
from scipy.stats import binom

from prosac import Model, prosac, ransac


class LineModel(Model):
    def __init__(self):
        self.m = 0.0
        self.b = 0.0
        self.last_fit_count = 0

    def fit(self, pts):
        pts = np.asarray(pts)
        self.last_fit_count = len(pts)
        xs = pts[:, 0]
        ys = pts[:, 1]
        if np.all(xs == xs[0]):
            self.m = 0.0
            self.b = float(np.mean(ys))
            return
        self.m, self.b = np.polyfit(xs, ys, 1)

    def predict(self, x):
        return self.m * x + self.b

    def error(self, data):
        return np.abs(data[:, 1] - self.predict(data[:, 0]))

    @staticmethod
    def get_complexity():
        return 2


class ConstantModel(Model):
    def __init__(self):
        self.value = 0.0
        self.last_fit_count = 0

    def fit(self, pts):
        pts = np.asarray(pts)
        self.last_fit_count = len(pts)
        self.value = float(np.mean(pts[:, 0]))

    def predict(self, data):
        return np.full(len(data), self.value)

    def error(self, data):
        return np.abs(data[:, 0] - self.value)

    @staticmethod
    def get_complexity():
        return 1


class Model4(Model):
    def __init__(self):
        self.value = 0.0

    def fit(self, pts):
        self.value = float(np.mean(pts[:, 0]))

    def predict(self, data):
        return np.full(len(data), self.value)

    def error(self, data):
        return np.abs(data[:, 0] - self.value)

    @staticmethod
    def get_complexity():
        return 4


class TestRansac(unittest.TestCase):
    def test_early_stopping_triggers_on_all_inliers(self):
        np.random.seed(0)
        xs = np.linspace(0, 10, 50)
        data = np.column_stack([xs, 2.0 * xs + 1.0])

        fit_calls = []

        class CountingLine(LineModel):
            def fit(self, pts):
                fit_calls.append(len(pts))
                super().fit(pts)

        model = ransac(data, CountingLine, tolerance=0.5, prob_inlier=0.5, p=0.99)
        # 1 draw hits 100% inliers >= 0.5 -> early stop + 1 refit on all 50 inliers
        self.assertEqual(fit_calls, [2, 50])
        self.assertAlmostEqual(model.m, 2.0, places=5)
        self.assertAlmostEqual(model.b, 1.0, places=5)

    def test_prob_inlier_one_does_not_crash(self):
        np.random.seed(0)
        xs = np.linspace(0, 10, 20)
        data = np.column_stack([xs, -3.0 * xs + 5.0])
        model = ransac(data, LineModel, tolerance=0.5, prob_inlier=1.0, p=0.99)
        self.assertAlmostEqual(model.m, -3.0, places=5)
        self.assertAlmostEqual(model.b, 5.0, places=5)
        self.assertEqual(model.last_fit_count, 20)

    def test_zero_inliers_raises_runtime_error(self):
        np.random.seed(0)
        data = np.column_stack([np.arange(10, dtype=float), np.arange(10, dtype=float)])
        with self.assertRaises(RuntimeError):
            ransac(data, LineModel, tolerance=-1.0, prob_inlier=0.5, p=0.99)

    def test_deterministic_with_numpy_seed(self):
        rng = np.random.default_rng(42)
        xs = rng.uniform(0, 10, 60)
        ys = 3.0 * xs - 2.0 + rng.normal(0, 0.5, 60)
        ys[:20] = rng.uniform(-20, 40, 20)
        data = np.column_stack([xs, ys])

        np.random.seed(123)
        m1 = ransac(data, LineModel, tolerance=1.5, prob_inlier=0.6, p=0.99)
        np.random.seed(123)
        m2 = ransac(data, LineModel, tolerance=1.5, prob_inlier=0.6, p=0.99)
        self.assertEqual(m1.m, m2.m)
        self.assertEqual(m1.b, m2.b)

    def test_invalid_inputs_raise_value_error(self):
        data = np.zeros((5, 2))
        with self.assertRaises(ValueError):
            ransac(np.zeros((1, 2)), LineModel, tolerance=1.0, prob_inlier=0.5)
        with self.assertRaises(ValueError):
            ransac(data, LineModel, tolerance=1.0, prob_inlier=0.0)
        with self.assertRaises(ValueError):
            ransac(data, LineModel, tolerance=1.0, prob_inlier=1.5)
        with self.assertRaises(ValueError):
            ransac(data, LineModel, tolerance=1.0, prob_inlier=0.5, p=1.0)
        with self.assertRaises(ValueError):
            ransac(data, LineModel, tolerance=1.0, prob_inlier=0.5, p=0.0)


class TestProsac(unittest.TestCase):
    def test_first_draw_samples_top_m_points(self):
        # Points sorted descending by quality: index 0 has value 0, index 1 has value 1, etc.
        data = np.column_stack([np.arange(10, dtype=float), np.zeros(10)])
        quality = np.arange(10, 0, -1, dtype=float)
        sampled = []

        class RecordingModel(LineModel):
            def fit(self, pts):
                sampled.append(pts[:, 0].tolist())
                super().fit(pts)

        prosac(
            data, quality, RecordingModel, tolerance=100.0, beta=0.1,
            eta0=0.05, psi=0.05, max_outlier_proportion=0.5,
            p_good_sample=0.99, max_number_of_draws=1,
        )
        # Draw 1 must sample indices {0, 1} (top m=2 points), NOT {0, 2}!
        self.assertEqual(sorted(sampled[0]), [0.0, 1.0])
        # Total fit calls: 1 draw + 1 final refit on all 10 inliers
        self.assertEqual(len(sampled), 2)
        self.assertEqual(len(sampled[1]), 10)

    def test_no_index_error_when_n_equals_m(self):
        data = np.array([[0.0, 1.0], [2.0, 5.0]])
        quality = np.array([2.0, 1.0])
        model = prosac(
            data, quality, LineModel, tolerance=0.5, beta=0.1,
            eta0=0.05, psi=0.05, max_outlier_proportion=0.5,
            p_good_sample=0.99, max_number_of_draws=10,
        )
        self.assertAlmostEqual(model.m, 2.0, places=5)
        self.assertAlmostEqual(model.b, 1.0, places=5)

    def test_no_index_error_when_pool_reaches_N(self):
        np.random.seed(0)
        # Scenarios that previously crashed with IndexError: index N is out of bounds
        for model_cls, N, eps in [(Model4, 200, 0.9), (LineModel, 50, 0.95)]:
            data = np.column_stack([np.arange(N, dtype=float), np.arange(N, dtype=float) * 0.0])
            # Make points distinct non-collinear/unmatched except minimal samples
            data[:, 1] = np.sin(np.arange(N, dtype=float)) * 100.0
            quality = np.arange(N, 0, -1, dtype=float)
            for opt in (True, False):
                model = prosac(
                    data, quality, model_cls, tolerance=0.01, beta=0.1,
                    eta0=0.05, psi=0.05, max_outlier_proportion=eps,
                    p_good_sample=0.99, max_number_of_draws=5000,
                    enable_n_star_optimization=opt,
                )
                self.assertIsInstance(model, model_cls)

    def test_max_number_of_draws_is_exact(self):
        np.random.seed(0)
        data = np.column_stack([np.arange(30, dtype=float), np.sin(np.arange(30)) * 50.0])
        quality = np.arange(30, 0, -1, dtype=float)
        draws = [0]

        class CountingModel(LineModel):
            def fit(self, pts):
                if len(pts) == 2:
                    draws[0] += 1
                super().fit(pts)

        prosac(
            data, quality, CountingModel, tolerance=1e-6, beta=0.1,
            eta0=0.05, psi=0.05, max_outlier_proportion=0.9,
            p_good_sample=0.99, max_number_of_draws=7,
        )
        # At most 7 draws (+ possibly 1 refit if best_inliers has size 2, which also has len==2)
        self.assertLessEqual(draws[0], 8)

        # Verify strictly with non-minimal refit separated via a flag
        total_fits = []

        class TrackFits(LineModel):
            def fit(self, pts):
                total_fits.append(len(pts))
                super().fit(pts)

        # Make all points inliers except keep I_N_min unreachable? No, make 3 points inliers
        data2 = np.column_stack([np.arange(30, dtype=float), np.sin(np.arange(30)) * 50.0])
        data2[:3, 1] = 2.0 * data2[:3, 0] + 1.0
        prosac(
            data2, quality, TrackFits, tolerance=0.1, beta=0.5,
            eta0=0.05, psi=0.05, max_outlier_proportion=0.5,
            p_good_sample=0.99, max_number_of_draws=5,
        )
        # Exactly 5 draws of size 2 + 1 final refit on the best inlier set (>= 3)
        self.assertEqual(len(total_fits), 6)
        self.assertEqual(total_fits[:5], [2, 2, 2, 2, 2])
        self.assertGreaterEqual(total_fits[5], 3)

    def test_refits_to_all_inliers_on_noisy_line(self):
        np.random.seed(42)
        n_inliers = 100
        n_outliers = 100
        xs_in = np.random.uniform(0, 10, n_inliers)
        ys_in = -4.0 * xs_in + 10.0 + np.random.randn(n_inliers) * 1.5
        xs_out = np.random.uniform(0, 10, n_outliers)
        ys_out = np.random.uniform(-30, 10, n_outliers)

        data = np.vstack([
            np.column_stack([xs_in, ys_in]),
            np.column_stack([xs_out, ys_out]),
        ])
        quality = np.concatenate([
            np.random.uniform(1.0, 2.0, n_inliers),
            np.random.uniform(0.0, 0.5, n_outliers),
        ])

        model = prosac(
            data, quality, LineModel, tolerance=3.0, beta=0.165,
            eta0=0.05, psi=0.05, max_outlier_proportion=0.55,
            p_good_sample=0.99, max_number_of_draws=10_000,
            enable_n_star_optimization=True,
        )
        # Refitted to ~100 inliers, not just 2 noisy points
        self.assertGreater(model.last_fit_count, 80)
        self.assertAlmostEqual(model.m, -4.0, delta=0.35)
        self.assertAlmostEqual(model.b, 10.0, delta=1.5)

    def test_n_star_optimization_finds_concentrated_front_inliers(self):
        # 10 exact inliers at the top, 90 outliers below.
        # Previously, `if I_n_test < i_min(m, n_test, beta): break` broke at n_test=61
        # and failed to find n_star=10.
        np.random.seed(0)
        N = 100
        xs = np.arange(N, dtype=float)
        ys = np.zeros(N, dtype=float)
        ys[:10] = 2.0 * xs[:10] + 1.0
        ys[10:] = -50.0 - xs[10:] * 3.0  # far outliers
        data = np.column_stack([xs, ys])
        quality = np.arange(N, 0, -1, dtype=float)

        fit_sizes = []

        class TrackLine(LineModel):
            def fit(self, pts):
                fit_sizes.append(len(pts))
                super().fit(pts)

        model = prosac(
            data, quality, TrackLine, tolerance=0.5, beta=0.1,
            eta0=0.05, psi=0.05, max_outlier_proportion=0.9,
            p_good_sample=0.99, max_number_of_draws=10_000,
            enable_n_star_optimization=True,
        )
        # Draw 1 finds all 10 inliers in U_10 -> P_{I_10} = 1.0 -> k_{10} = 1 -> stops after 1 draw + 1 refit!
        self.assertEqual(fit_sizes, [2, 10])
        self.assertAlmostEqual(model.m, 2.0, places=5)
        self.assertAlmostEqual(model.b, 1.0, places=5)

    def test_small_collinear_outlier_cluster_does_not_freeze_pool(self):
        # 4 collinear outliers ranked highest, followed by 100 true inliers and 96 outliers.
        # PROSAC must NOT clamp n_star=4 before reaching I_N_min.
        np.random.seed(0)
        xs_bad = np.array([0.0, 1.0, 2.0, 3.0])
        ys_bad = 10.0 * xs_bad - 50.0  # wrong line, only 4 points
        xs_in = np.linspace(0.0, 10.0, 100)
        ys_in = -2.0 * xs_in + 5.0
        xs_out = np.random.uniform(0.0, 10.0, 96)
        ys_out = np.random.uniform(-40.0, 40.0, 96)

        data = np.vstack([
            np.column_stack([xs_bad, ys_bad]),
            np.column_stack([xs_in, ys_in]),
            np.column_stack([xs_out, ys_out]),
        ])
        quality = np.arange(len(data), 0, -1, dtype=float)

        model = prosac(
            data, quality, LineModel, tolerance=0.5, beta=0.1,
            eta0=0.05, psi=0.05, max_outlier_proportion=0.55,
            p_good_sample=0.99, max_number_of_draws=10_000,
            enable_n_star_optimization=True,
        )
        self.assertAlmostEqual(model.m, -2.0, places=4)
        self.assertAlmostEqual(model.b, 5.0, places=4)
        self.assertGreaterEqual(model.last_fit_count, 100)

    def test_single_parameter_model_complexity_one(self):
        np.random.seed(0)
        data = np.concatenate([
            np.full((20, 1), 5.0),
            np.linspace(20.0, 50.0, 20).reshape(-1, 1),
        ])
        quality = np.arange(40, 0, -1, dtype=float)
        model = prosac(
            data, quality, ConstantModel, tolerance=0.5, beta=0.1,
            eta0=0.05, psi=0.05, max_outlier_proportion=0.6,
            p_good_sample=0.99, max_number_of_draws=100,
        )
        self.assertAlmostEqual(model.value, 5.0, places=5)
        self.assertEqual(model.last_fit_count, 20)

    def test_exact_binomial_i_min_matches_paper_eq8(self):
        # Directly verify Eq. 8 formula used in prosac against brute-force binomial tail sum
        for m, n, beta, psi in [
            (2, 10, 0.1, 0.05),
            (2, 3, 0.5, 0.5),  # exact boundary tie P(X >= 1) == 0.5 (not < 0.5)
            (2, 2, 0.2, 0.05),  # n == m
            (4, 50, 0.0, 0.05),  # beta == 0
            (4, 50, 1.0, 0.05),  # beta == 1
            (7, 250, 0.05, 0.05),
        ]:
            trials = max(n - m, 0)
            q = int(binom.isf(psi, trials, beta))
            computed = m + q + 1 + int(binom.sf(q, trials, beta) >= psi)

            # Brute-force Eq. 8: min{ j in [m, n+1] : sum_{i=j}^n P_n^R(i) < psi }
            expected = n + 1
            for j in range(m, n + 2):
                tail = sum(binom.pmf(i - m, trials, beta) for i in range(j, n + 1))
                if tail < psi:
                    expected = j
                    break
            self.assertEqual(computed, expected, f"Mismatch for m={m}, n={n}, beta={beta}, psi={psi}")

    def test_zero_inliers_raises_runtime_error(self):
        data = np.column_stack([np.arange(10, dtype=float), np.arange(10, dtype=float)])
        quality = np.arange(10, 0, -1, dtype=float)
        with self.assertRaises(RuntimeError):
            prosac(
                data, quality, LineModel, tolerance=-1.0, beta=0.1,
                eta0=0.05, psi=0.05, max_outlier_proportion=0.5,
                p_good_sample=0.99, max_number_of_draws=5,
            )

    def test_invalid_inputs_raise_value_error(self):
        data = np.zeros((10, 2))
        quality = np.arange(10, dtype=float)
        base = dict(
            data=data, quality=quality, model_type=LineModel, tolerance=1.0,
            beta=0.1, eta0=0.05, psi=0.05, max_outlier_proportion=0.5,
            p_good_sample=0.99, max_number_of_draws=10,
        )
        invalid_overrides = [
            {"data": np.zeros((1, 2)), "quality": np.zeros(1)},
            {"quality": np.zeros(5)},
            {"beta": -0.1},
            {"beta": 1.1},
            {"eta0": 0.0},
            {"eta0": 1.0},
            {"psi": 0.0},
            {"psi": 1.0},
            {"max_outlier_proportion": -0.1},
            {"max_outlier_proportion": 1.0},
            {"p_good_sample": 0.0},
            {"p_good_sample": 1.0},
            {"max_number_of_draws": 0},
        ]
        for overrides in invalid_overrides:
            kwargs = {**base, **overrides}
            with self.assertRaises(ValueError, msg=f"Failed to reject {overrides}"):
                prosac(**kwargs)


if __name__ == "__main__":
    unittest.main()
