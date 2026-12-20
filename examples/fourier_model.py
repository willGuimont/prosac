import time

import matplotlib.pyplot as plt
import numpy as np

from prosac import Model, prosac, ransac


class FourierModel(Model):
    """5-parameter Fourier series model: c0 + c1*cos(x) + c2*sin(x) + c3*cos(2x) + c4*sin(2x)."""

    def __init__(self):
        self.coeffs = np.zeros(5)

    @staticmethod
    def _design(xs):
        xs = np.asarray(xs)
        return np.column_stack([
            np.ones_like(xs),
            np.cos(xs),
            np.sin(xs),
            np.cos(2 * xs),
            np.sin(2 * xs),
        ])

    def fit(self, pts):
        xs = pts[:, 0]
        ys = pts[:, 1]
        design = self._design(xs)
        if len(xs) == self.get_complexity():
            try:
                self.coeffs = np.linalg.solve(design, ys)
                return
            except np.linalg.LinAlgError:
                pass
        self.coeffs, *_ = np.linalg.lstsq(design, ys, rcond=None)

    def predict(self, x):
        return self._design(x) @ self.coeffs

    def error(self, data):
        return np.abs(data[:, 1] - self.predict(data[:, 0]))

    @staticmethod
    def get_complexity():
        return 5


def make_counting_model(base_cls):
    """Wrap a Model subclass to count minimal-sample draws (excluding the final inlier refit)."""

    class CountingModel(base_cls):
        draws = 0

        def fit(self, pts):
            if len(pts) == self.get_complexity():
                type(self).draws += 1
            super().fit(pts)

    return CountingModel


def generate_data(f, n_inliers, n_outliers, x_range=(0.0, 2 * np.pi), y_range=(-12.0, 12.0), noise=0.2):
    xs_in = np.random.uniform(*x_range, n_inliers)
    ys_in = f(xs_in) + np.random.randn(n_inliers) * noise

    xs_out = np.random.uniform(*x_range, n_outliers)
    ys_out = np.random.uniform(*y_range, n_outliers)

    data = np.vstack([
        np.column_stack([xs_in, ys_in]),
        np.column_stack([xs_out, ys_out]),
    ])
    # Realistic imperfect quality scores: inliers tend to score higher, with overlap from outliers
    quality = np.concatenate([
        np.random.beta(3, 2, n_inliers),
        np.random.beta(2, 4, n_outliers),
    ])
    is_true_inlier = np.array([True] * n_inliers + [False] * n_outliers)
    return data, quality, is_true_inlier, x_range, y_range


if __name__ == '__main__':
    np.random.seed(4)

    true_coeffs = np.array([0.5, 2.5, -1.5, -1.0, 1.2])


    def ground_truth(x):
        return FourierModel._design(x) @ true_coeffs


    # 80% outliers with a 5-parameter model (m=5):
    # RANSAC needs O((1 / 0.2)^5) = O(3,125) samples, whereas PROSAC exploits quality ordering.
    n_inliers = 80
    n_outliers = 320
    data, quality, is_true_inlier, x_range, y_range = generate_data(ground_truth, n_inliers, n_outliers)

    x_min, x_max = x_range
    y_min, y_max = y_range
    tolerance = 0.6

    # Geometric upper bound on beta: vertical band of width 2 * tolerance inside [y_min, y_max]
    data_area = (x_max - x_min) * (y_max - y_min)
    tolerance_area = 2 * tolerance * (x_max - x_min)
    beta = min((tolerance_area / data_area) * 1.1, 1.0)

    # Slight underestimate of the true inlier fraction (20% -> 18%)
    prob_inlier = (n_inliers / (n_inliers + n_outliers)) * 0.9
    p = 0.99

    ProsacModel = make_counting_model(FourierModel)
    t0 = time.perf_counter()
    model_prosac = prosac(
        data, quality, ProsacModel, tolerance, beta,
        eta0=0.05, psi=0.05, max_outlier_proportion=(1 - prob_inlier),
        p_good_sample=p, max_number_of_draws=60_000,
        enable_n_star_optimization=True,
    )
    prosac_ms = (time.perf_counter() - t0) * 1000

    RansacModel = make_counting_model(FourierModel)
    t0 = time.perf_counter()
    model_ransac = ransac(data, RansacModel, tolerance, prob_inlier=prob_inlier, p=p)
    ransac_ms = (time.perf_counter() - t0) * 1000

    xs = np.linspace(x_min, x_max, 300)
    y_true = ground_truth(xs)
    y_prosac = model_prosac.predict(xs)
    y_ransac = model_ransac.predict(xs)

    rmse_prosac = float(np.sqrt(np.mean((y_prosac - y_true) ** 2)))
    rmse_ransac = float(np.sqrt(np.mean((y_ransac - y_true) ** 2)))
    draw_speedup = RansacModel.draws / max(ProsacModel.draws, 1)
    time_speedup = ransac_ms / max(prosac_ms, 1e-9)

    print(
        f'Dataset: {n_inliers} inliers + {n_outliers} outliers ({100 * n_outliers / (n_inliers + n_outliers):.0f}% outliers), model complexity m = {FourierModel.get_complexity()}')
    print(f'Ground truth coeffs: {np.round(true_coeffs, 3)}')
    print(
        f'PROSAC: {ProsacModel.draws:5d} draws | {prosac_ms:7.2f} ms | RMSE = {rmse_prosac:.3f} | coeffs = {np.round(model_prosac.coeffs, 3)}')
    print(
        f'RANSAC: {RansacModel.draws:5d} draws | {ransac_ms:7.2f} ms | RMSE = {rmse_ransac:.3f} | coeffs = {np.round(model_ransac.coeffs, 3)}')
    print(f'Speedup: {draw_speedup:.0f}x fewer draws ({time_speedup:.0f}x faster)')

    # Build a 3-panel comparison figure
    fig = plt.figure(figsize=(13, 5.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.7, 1.0])
    ax_fit = fig.add_subplot(gs[:, 0])
    ax_qual = fig.add_subplot(gs[0, 1])
    ax_perf = fig.add_subplot(gs[1, 1])

    # Panel 1: Model fits vs ground truth, points colored by quality
    order = np.argsort(quality)  # plot higher-quality points on top
    sc = ax_fit.scatter(
        data[order, 0], data[order, 1],
        c=quality[order], cmap='viridis', s=24, alpha=0.85,
        edgecolors='none', zorder=2,
    )
    cbar = fig.colorbar(sc, ax=ax_fit, pad=0.02)
    cbar.set_label('Point quality score')

    ax_fit.plot(xs, y_true, color='black', linestyle='--', linewidth=2.5, label='Ground truth', zorder=5)
    ax_fit.plot(
        xs, y_prosac, color='#e63946', linewidth=2.2,
        label=f'PROSAC ({ProsacModel.draws:,} draws, RMSE={rmse_prosac:.3f})', zorder=4,
    )
    ax_fit.plot(
        xs, y_ransac, color='#1d70b8', linestyle='-.', linewidth=2.0,
        label=f'RANSAC ({RansacModel.draws:,} draws, RMSE={rmse_ransac:.3f})', zorder=3,
    )
    ax_fit.set_xlim(x_min, x_max)
    ax_fit.set_ylim(y_min, y_max)
    ax_fit.set_xlabel('x')
    ax_fit.set_ylabel('y')
    ax_fit.set_title(f'5-Parameter Fourier Fit ({100 * n_outliers / (n_inliers + n_outliers):.0f}% Outliers)')
    ax_fit.legend(loc='upper right', framealpha=0.92)
    ax_fit.grid(True, alpha=0.25)

    # Panel 2: Inlier ratio among top-n quality-sorted points (cf. Fig. 2 of Chum & Matas 2005)
    sorted_inliers = is_true_inlier[np.argsort(quality)[::-1]]
    ns = np.arange(1, len(data) + 1)
    inlier_fraction = np.cumsum(sorted_inliers) / ns
    ax_qual.plot(ns, inlier_fraction, color='#2a9d8f', linewidth=2.0, label='Top-$n$ inlier fraction $\\varepsilon_n$')
    ax_qual.axhline(
        n_inliers / len(data), color='gray', linestyle='--', linewidth=1.2,
        label=f'Global inlier rate ({100 * n_inliers / len(data):.0f}%)',
    )
    ax_qual.set_xlim(1, len(data))
    ax_qual.set_ylim(0, 1.05)
    ax_qual.set_xlabel('Top-$n$ correspondences by quality')
    ax_qual.set_ylabel('Inlier fraction $\\varepsilon_n$')
    ax_qual.set_title('Inlier Fraction vs. Quality Rank')
    ax_qual.legend(loc='upper right', fontsize=8.5)
    ax_qual.grid(True, alpha=0.25)

    # Panel 3: Samples drawn (log scale) + runtime/speedup annotation
    labels = ['PROSAC', 'RANSAC']
    draws_vals = [ProsacModel.draws, RansacModel.draws]
    times_vals = [prosac_ms, ransac_ms]
    colors = ['#e63946', '#1d70b8']
    bars = ax_perf.bar(labels, draws_vals, color=colors, width=0.5)
    ax_perf.set_yscale('log')
    ax_perf.set_ylim(0.5, max(draws_vals) * 12)
    ax_perf.set_ylabel('Samples drawn (log scale)')
    ax_perf.set_title(f'Efficiency: {draw_speedup:.0f}x Fewer Draws ({time_speedup:.0f}x Faster)')
    ax_perf.grid(True, axis='y', alpha=0.25)

    for bar, d, ms in zip(bars, draws_vals, times_vals):
        ax_perf.text(
            bar.get_x() + bar.get_width() / 2,
            d * 1.35,
            f'{d:,} draws\n({ms:.1f} ms)',
            ha='center', va='bottom', fontsize=9, fontweight='bold',
        )

    plt.show()
