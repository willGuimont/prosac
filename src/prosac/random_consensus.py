from abc import ABC, abstractmethod

import numpy as np
from scipy.stats import binom


class Model(ABC):
    @abstractmethod
    def fit(self, pts):
        ...

    @abstractmethod
    def error(self, data):
        ...

    @abstractmethod
    def predict(self, data):
        ...

    @staticmethod
    @abstractmethod
    def get_complexity():
        ...


def ransac(data, model_type, tolerance, prob_inlier, p=0.99):
    """
    Random sample consensus (RANSAC)
    :param data: Data to fit
    :param model_type: Model subclass
    :param tolerance: Tolerance on the error to consider a point inlier to a model
    :param prob_inlier: Probability that a point is an inlier (inliers / (inliers + outliers))
    :param p: Desired probability that there is at least one good sample
    :return: A model of type model_type, fitted to the inliers
    """
    data = np.asarray(data)
    m = model_type.get_complexity()
    n = data.shape[0]

    if m < 1:
        raise ValueError("Model complexity must be at least 1")
    if n < m:
        raise ValueError(f"Not enough data points ({n}) for model complexity ({m})")
    if not (0 < prob_inlier <= 1):
        raise ValueError("prob_inlier must be in (0, 1]")
    if not (0 < p < 1):
        raise ValueError("p must be in (0, 1)")

    if prob_inlier == 1.0:
        max_times = 1
    else:
        logval = np.log1p(-(prob_inlier ** m))
        max_times = max(1, int(np.ceil(np.log(1 - p) / logval)))

    best_num_inliers = 0
    best_inliers = None
    best_model = None

    for _ in range(max_times):
        pts = data[np.random.choice(n, m, replace=False)]
        model = model_type()
        model.fit(pts)
        error = model.error(data)
        is_inlier = error < tolerance
        num_inliers = int(is_inlier.sum())
        if num_inliers > best_num_inliers:
            best_num_inliers = num_inliers
            best_inliers = data[is_inlier]
            best_model = model
        if num_inliers / n >= prob_inlier:
            best_inliers = data[is_inlier]
            best_model = model
            break

    if best_inliers is not None and len(best_inliers) >= m:
        model = model_type()
        model.fit(best_inliers)
        return model
    if best_model is not None:
        return best_model
    raise RuntimeError("RANSAC failed to find a model with any inliers")


def prosac(data, quality, model_type, tolerance, beta, eta0, psi,
           max_outlier_proportion, p_good_sample, max_number_of_draws,
           enable_n_star_optimization=True):
    """
    Progressive sample consensus algorithm (PROSAC)
    Based on Chum & Matas (CVPR 2005), "Matching with PROSAC - Progressive Sample Consensus".
    :param data: Data to fit
    :param quality: Point quality scores (higher is better)
    :param model_type: Model subclass
    :param tolerance: Tolerance on the error to consider a point inlier to a model
    :param beta: Probability that an incorrect model is supported by a random correspondence not in the sample
    :param eta0: Maximum probability that a solution with more than I_{n*} inliers in U_{n*} exists and was not found after k samples (typically 0.05, Sec. 2.2 of Chum & Matas 2005)
    :param psi: Maximum probability that I_{n*} out of n* data points are inliers by chance (typically 0.05, Eq. 8 of Chum & Matas 2005)
    :param max_outlier_proportion: Maximum allowed outlier proportion in the input data, used to compute T_N (can be as high as 0.95)
    :param p_good_sample: Probability that at least one of the T_N random samples is free of outliers
    :param max_number_of_draws: Maximum number of draws
    :param enable_n_star_optimization: Enable early stopping by optimizing termination length n*
    :return: A model of type model_type, fitted to the inliers
    """
    data = np.asarray(data)
    quality = np.asarray(quality)
    num_points = data.shape[0]
    num_points_to_sample = model_type.get_complexity()

    if num_points_to_sample < 1:
        raise ValueError("Model complexity must be at least 1")
    if quality.ndim != 1 or len(quality) != num_points:
        raise ValueError("quality must be a 1D array with the same length as data")
    if num_points < num_points_to_sample:
        raise ValueError(
            f"Not enough data points ({num_points}) for model complexity ({num_points_to_sample})"
        )
    if not (0 <= beta <= 1):
        raise ValueError("beta must be in [0, 1]")
    if not (0 < eta0 < 1):
        raise ValueError("eta0 must be in (0, 1)")
    if not (0 < psi < 1):
        raise ValueError("psi must be in (0, 1)")
    if not (0 <= max_outlier_proportion < 1):
        raise ValueError("max_outlier_proportion must be in [0, 1)")
    if not (0 < p_good_sample < 1):
        raise ValueError("p_good_sample must be in (0, 1)")
    if max_number_of_draws < 1:
        raise ValueError("max_number_of_draws must be at least 1")

    indexes = np.argsort(quality)
    data = data[indexes[::-1]]

    def niter_ransac(p, epsilon, s, n_max):
        """
        Compute the maximum number of iterations for RANSAC
        :param p: Probability that at least one of the random samples picked up by RANSAC is free of outliers
        :param epsilon: Proportion of outliers
        :param s: Sample size
        :param n_max: Upper bound on the number of iterations (-1 means INT32_MAX)
        :return: maximum number of iterations for RANSAC
        """
        if n_max == -1:
            n_max = int(np.iinfo(np.int32).max)
        if not (n_max >= 1):
            raise ValueError('n_max must be positive')
        if epsilon <= 0:
            return 1
        if epsilon >= 1:
            return int(n_max)
        logarg = -np.exp(s * np.log(1 - epsilon))
        if logarg <= -1.0:
            return 1
        logval = np.log1p(logarg)
        n_iter = np.log(1 - p) / logval
        if logval < 0 and n_iter < n_max:
            return max(1, int(np.ceil(n_iter)))
        return int(n_max)

    N = num_points
    m = num_points_to_sample

    # Non-randomness thresholds I_n^min (Eqs. 7-8 of Chum & Matas 2005):
    # I_n^min = min{ j : sum_{i=j}^{n} B(i - m; n - m, beta) < psi }
    trials = np.maximum(np.arange(N + 1) - m, 0)
    q = binom.isf(psi, trials, beta).astype(int)
    I_min = m + q + 1 + (binom.sf(q, trials, beta) >= psi).astype(int)

    T_N = niter_ransac(p_good_sample, max_outlier_proportion, m, -1)
    I_N_min = (1 - max_outlier_proportion) * N

    n_star = N
    I_n_star = 0
    P_n_star = 0.0
    I_N_best = 0
    best_model = None
    best_inliers = None

    t = 0
    n = m
    T_n = float(T_N)

    for i in range(m):
        T_n = T_n * (n - i) / (N - i)

    T_n_prime = 1
    k_n_star = T_N
    j_offsets = np.arange(m)[:, None]

    while (
            ((I_N_best < I_N_min) or (I_n_star < I_min[n_star]) or (t < k_n_star))
            and (t < T_N)
            and (t < max_number_of_draws)
    ):
        t = t + 1

        # 1. Choice of the hypothesis generation set (Eqs. 3-5)
        if (t > T_n_prime) and (n < n_star):
            T_nplus1 = (T_n * (n + 1)) / (n + 1 - m)
            n = n + 1
            T_n_prime = T_n_prime + max(1, int(np.ceil(T_nplus1 - T_n)))
            T_n = T_nplus1

        # 2. Semi-random sample M_t of size m (Eq. 6)
        if t > T_n_prime:
            pts_idx = np.random.choice(n, m, replace=False)
        elif m > 1:
            pts_idx = np.append(np.random.choice(n - 1, m - 1, replace=False), n - 1)
        else:
            pts_idx = np.array([n - 1], dtype=int)

        sample = data[pts_idx]

        # 3. Model parameter estimation
        model = model_type()
        model.fit(sample)

        # 4. Model verification
        error = model.error(data)
        is_inlier = error < tolerance
        I_N = int(is_inlier.sum())

        if I_N > I_N_best:
            I_N_best = I_N
            best_model = model
            best_inliers = data[is_inlier]

            # Only narrow termination length n* once the consensus set meets I_N_min;
            # otherwise clamping n < n_star would prevent the pool from growing past a
            # small local cluster while the loop is forced to continue by I_N_best < I_N_min.
            if I_N >= I_N_min:
                # Update termination length n* to minimize k_{n*}(eta0) subject to I_{n*} >= I_{n*}^min
                # (Sec. 2.2, Eqs. 9, 10, 12 of Chum & Matas 2005)
                if enable_n_star_optimization and N > m:
                    I_cum = np.cumsum(is_inlier)
                    ns = np.arange(m + 1, N + 1)
                    I_ns = I_cum[m:]
                    valid = I_ns >= I_min[m + 1:]
                    v_ns = ns[valid]
                    v_Is = I_ns[valid]
                    if len(v_ns) > 0:
                        P_In = np.prod((v_Is[None, :] - j_offsets) / (v_ns[None, :] - j_offsets), axis=0)
                        best_idx = len(P_In) - 1 - int(np.argmax(P_In[::-1]))
                        P_best = float(P_In[best_idx])
                        if P_best > P_n_star:
                            n_star = int(v_ns[best_idx])
                            I_n_star = int(v_Is[best_idx])
                            P_n_star = P_best
                            if P_best >= 1.0:
                                k_n_star = 1
                            else:
                                k_n = np.log(eta0) / np.log1p(-P_best)
                                k_n_star = max(1, int(np.ceil(k_n))) if k_n < T_N else T_N
                elif I_N >= I_min[N]:
                    P_best = float(np.prod((I_N - np.arange(m)) / (N - np.arange(m))))
                    if P_best > P_n_star:
                        n_star = N
                        I_n_star = I_N
                        P_n_star = P_best
                        if P_best >= 1.0:
                            k_n_star = 1
                        else:
                            k_n = np.log(eta0) / np.log1p(-P_best)
                            k_n_star = max(1, int(np.ceil(k_n))) if k_n < T_N else T_N

    if best_inliers is not None and len(best_inliers) >= m:
        model = model_type()
        model.fit(best_inliers)
        return model
    if best_model is not None:
        return best_model
    raise RuntimeError("PROSAC failed to find a model with any inliers")
