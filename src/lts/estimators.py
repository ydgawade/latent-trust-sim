"""Trust estimators: the proposed model and three baselines.

All estimators share a common minimal interface so experiments can treat
them polymorphically:

- `.state()` -> `(ahat, ohat, dhat, tau)` — current smoothed indicators and
  trust estimate (baselines that don't use all four fields return 0.0 for
  the unused ones, and `tau` is always the reported trust estimate).
- `.update(alpha, omega, dwell, dwell_calib)` — incorporate one step's
  observation and advance internal state.
- `.reset()` — clear internal state for a new session.

Where a baseline requires fitting (HMM), fitting happens once on a
training split via `.fit(sessions)` before evaluation, mirroring how such
a model would be calibrated once and then deployed online.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    ex = np.exp(x)
    return ex / (1.0 + ex)


# --------------------------------------------------------------------------
# Proposed model
# --------------------------------------------------------------------------


@dataclass
class ProposedEstimator:
    """The exponentially-smoothed weighted-indicator trust estimator.

    Implements:

        ahat_t = beta*ahat_{t-1} + (1-beta)*alpha_t
        ohat_t = beta*ohat_{t-1} + (1-beta)*omega_t
        dhat_t = beta*dhat_{t-1} + (1-beta)*sigmoid((d_t - mu_d)/gamma_d)
        tau_t  = clip(w_a*ahat_t + w_d*dhat_t - w_o*ohat_t + b, 0, 1)

    ``mu_d`` (median) and ``gamma_d`` (interquartile range) are estimated
    once from a calibration window of the first `calib_window` dwell
    observations of the session and then frozen.

    Parameters
    ----------
    beta : float
        Smoothing factor in (0, 1).
    w_a, w_d, w_o : float
        Indicator weights.
    b : float
        Intercept/bias.
    calib_window : int
        Number of initial observations used to set mu_d, gamma_d.
    """

    beta: float = 0.8
    w_a: float = 0.45
    w_d: float = 0.25
    w_o: float = 0.30
    b: float = 0.50
    calib_window: int = 5

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.ahat = 0.0
        self.ohat = 0.0
        self.dhat = 0.0
        self.tau = float(np.clip(self.b, 0.0, 1.0))
        self._mu_d: Optional[float] = None
        self._gamma_d: Optional[float] = None
        self._n = 0

    def state(self):
        return self.ahat, self.ohat, self.dhat, self.tau

    def _calibrate_if_needed(self, dwell_calib: Sequence[float]):
        if self._mu_d is None and len(dwell_calib) >= self.calib_window:
            arr = np.asarray(dwell_calib[: self.calib_window], dtype=float)
            self._mu_d = float(np.median(arr))
            q75, q25 = np.percentile(arr, [75, 25])
            iqr = float(q75 - q25)
            self._gamma_d = max(iqr, 1e-3)

    def update(self, alpha: int, omega: int, dwell: float, dwell_calib: Sequence[float]):
        self._calibrate_if_needed(dwell_calib)
        mu_d = self._mu_d if self._mu_d is not None else dwell
        gamma_d = self._gamma_d if self._gamma_d is not None else 1.0

        d_ind = _sigmoid((dwell - mu_d) / gamma_d)

        self.ahat = self.beta * self.ahat + (1 - self.beta) * alpha
        self.ohat = self.beta * self.ohat + (1 - self.beta) * omega
        self.dhat = self.beta * self.dhat + (1 - self.beta) * d_ind

        self.tau = float(
            np.clip(self.w_a * self.ahat + self.w_d * self.dhat - self.w_o * self.ohat + self.b, 0.0, 1.0)
        )
        self._n += 1
        return self.tau


# --------------------------------------------------------------------------
# Baseline 1: Bayesian trust updating (Beta posterior)
# --------------------------------------------------------------------------


class BayesianTrustEstimator:
    """Beta posterior over recommender reliability, trust = posterior mean.

    The "outcome" used to update the Beta posterior is agreement between
    the user's action and the recommendation (acceptance counts as a
    success pseudo-observation; override counts as a failure
    pseudo-observation; deferral is not counted). This models trust as
    belief about recommender reliability inferred from the user's own
    revealed agreement, a standard Bayesian trust-updating baseline.

    Parameters
    ----------
    a0, b0 : float
        Prior Beta shape parameters.
    """

    def __init__(self, a0: float = 2.0, b0: float = 2.0):
        self.a0 = a0
        self.b0 = b0
        self.reset()

    def reset(self):
        self.a = self.a0
        self.b = self.b0
        self.tau = self.a / (self.a + self.b)

    def state(self):
        return 0.0, 0.0, 0.0, self.tau

    def update(self, alpha: int, omega: int, dwell: float, dwell_calib: Sequence[float]):
        if alpha:
            self.a += 1.0
        elif omega:
            self.b += 1.0
        # deferral: no update
        self.tau = self.a / (self.a + self.b)
        return self.tau


# --------------------------------------------------------------------------
# Baseline 2: Two-state HMM (Baum-Welch / EM), Gaussian emissions on a
# scalar behavioral summary.
# --------------------------------------------------------------------------


class HMMTrustEstimator:
    """Two-state (low/high trust) HMM with Gaussian emissions.

    The observation fed to the HMM at each step is a scalar composite
    ``o_t = alpha_t - omega_t + 0.3*z(dwell_t)`` (z-scored dwell within
    the session's calibration window), which is a simple, interpretable
    per-step behavioral summary. Transition and emission parameters are
    fit by EM (Baum-Welch) on a training split of sessions; trust is
    reported online via the forward-filtered state posterior's expected
    value, where state "high" maps to trust value `high_value` and "low"
    maps to `low_value`.

    Parameters
    ----------
    low_value, high_value : float
        Trust values assigned to the two latent states.
    n_iter : int
        EM iterations during `.fit`.
    random_state : int
        Seed for parameter initialization.
    """

    def __init__(self, low_value: float = 0.3, high_value: float = 0.8, n_iter: int = 50, random_state: int = 0):
        self.low_value = low_value
        self.high_value = high_value
        self.n_iter = n_iter
        self.random_state = random_state
        self.fitted = False
        # Default (pre-fit) parameters: mild persistence, separated means.
        self.pi = np.array([0.5, 0.5])
        self.A = np.array([[0.85, 0.15], [0.15, 0.85]])
        self.means = np.array([-0.3, 0.6])
        self.stds = np.array([0.5, 0.5])
        self.reset()

    def reset(self):
        self.log_alpha_prev: Optional[np.ndarray] = None  # forward message (unnormalized log)
        self.tau = float(self.pi[0] * self.low_value + self.pi[1] * self.high_value)

    def state(self):
        return 0.0, 0.0, 0.0, self.tau

    @staticmethod
    def _obs(alpha: int, omega: int, dwell: float, mu_d: float, sigma_d: float) -> float:
        z = (dwell - mu_d) / sigma_d if sigma_d > 1e-6 else 0.0
        return alpha - omega + 0.3 * z

    def _emission_pdf(self, o: float) -> np.ndarray:
        p = np.empty(2)
        for k in range(2):
            var = max(self.stds[k] ** 2, 1e-4)
            p[k] = np.exp(-0.5 * (o - self.means[k]) ** 2 / var) / np.sqrt(2 * np.pi * var)
        return np.clip(p, 1e-12, None)

    def _session_obs(self, session) -> np.ndarray:
        dwell = session.dwell
        calib = dwell[: min(5, len(dwell))]
        mu_d = float(np.median(calib)) if len(calib) else float(np.median(dwell))
        sigma_d = float(np.std(calib)) if len(calib) else float(np.std(dwell))
        sigma_d = max(sigma_d, 1e-3)
        obs = np.array(
            [self._obs(a, o, d, mu_d, sigma_d) for a, o, d in zip(session.alpha, session.omega, dwell)]
        )
        return obs

    def fit(self, sessions: List) -> None:
        """Fit transition and emission parameters via EM (Baum-Welch).

        Parameters
        ----------
        sessions : list of simulator.UserSession
            Training sessions (behavior only; ground-truth T is not used).
        """
        rng = np.random.default_rng(self.random_state)
        all_obs = [self._session_obs(s) for s in sessions]

        # k-means-ish init for emission means from pooled observations
        pooled = np.concatenate(all_obs)
        lo, hi = np.percentile(pooled, [30, 70])
        means = np.array([lo, hi])
        stds = np.array([pooled.std() + 1e-3, pooled.std() + 1e-3])
        A = self.A.copy()
        pi = self.pi.copy()

        for _ in range(self.n_iter):
            gamma_sum0 = np.zeros(2)
            xi_sum = np.zeros((2, 2))
            gamma_all = []
            pi_acc = np.zeros(2)

            for obs in all_obs:
                T_len = len(obs)
                emis = np.zeros((T_len, 2))
                for tt in range(T_len):
                    for k in range(2):
                        var = max(stds[k] ** 2, 1e-4)
                        emis[tt, k] = np.exp(-0.5 * (obs[tt] - means[k]) ** 2 / var) / np.sqrt(2 * np.pi * var)
                emis = np.clip(emis, 1e-12, None)

                # forward
                alpha_f = np.zeros((T_len, 2))
                c = np.zeros(T_len)
                alpha_f[0] = pi * emis[0]
                c[0] = alpha_f[0].sum()
                alpha_f[0] /= c[0]
                for tt in range(1, T_len):
                    alpha_f[tt] = (alpha_f[tt - 1] @ A) * emis[tt]
                    c[tt] = alpha_f[tt].sum()
                    if c[tt] < 1e-300:
                        c[tt] = 1e-300
                    alpha_f[tt] /= c[tt]

                # backward
                beta_b = np.zeros((T_len, 2))
                beta_b[-1] = 1.0
                for tt in range(T_len - 2, -1, -1):
                    beta_b[tt] = (A @ (emis[tt + 1] * beta_b[tt + 1])) / max(c[tt + 1], 1e-300)

                gamma = alpha_f * beta_b
                gamma /= np.clip(gamma.sum(axis=1, keepdims=True), 1e-300, None)
                gamma_all.append(gamma)
                pi_acc += gamma[0]
                gamma_sum0 += gamma[:-1].sum(axis=0)

                for tt in range(T_len - 1):
                    xi = (
                        alpha_f[tt][:, None]
                        * A
                        * emis[tt + 1][None, :]
                        * beta_b[tt + 1][None, :]
                        / max(c[tt + 1], 1e-300)
                    )
                    xi_sum += xi

            pi = pi_acc / len(all_obs)
            pi = np.clip(pi, 1e-6, None)
            pi /= pi.sum()

            A_new = xi_sum / np.clip(gamma_sum0[:, None], 1e-12, None)
            A_new = np.clip(A_new, 1e-6, None)
            A_new /= A_new.sum(axis=1, keepdims=True)
            A = A_new

            all_gamma_flat = np.concatenate(gamma_all, axis=0)
            all_obs_flat = np.concatenate(all_obs)
            for k in range(2):
                w = all_gamma_flat[:, k]
                wsum = w.sum()
                if wsum < 1e-8:
                    continue
                means[k] = float((w * all_obs_flat).sum() / wsum)
                var = float((w * (all_obs_flat - means[k]) ** 2).sum() / wsum)
                stds[k] = float(np.sqrt(max(var, 1e-4)))

        # Ensure state 0 = low, state 1 = high by sorted means
        order = np.argsort(means)
        self.means = means[order]
        self.stds = stds[order]
        self.A = A[order][:, order]
        self.pi = pi[order]
        self.fitted = True

    def reset_for_session(self, session) -> None:
        """Recompute mu_d/sigma_d calibration for a new session and reset filter."""
        dwell = session.dwell
        calib = dwell[: min(5, len(dwell))]
        self._mu_d = float(np.median(calib)) if len(calib) else float(np.median(dwell))
        self._sigma_d = float(np.std(calib)) if len(calib) else float(np.std(dwell))
        self._sigma_d = max(self._sigma_d, 1e-3)
        self.log_alpha_prev = None
        self.tau = float(self.pi[0] * self.low_value + self.pi[1] * self.high_value)

    def update(self, alpha: int, omega: int, dwell: float, dwell_calib: Sequence[float]):
        if not hasattr(self, "_mu_d"):
            calib = list(dwell_calib) if dwell_calib else [dwell]
            self._mu_d = float(np.median(calib))
            self._sigma_d = max(float(np.std(calib)), 1e-3)

        o = self._obs(alpha, omega, dwell, self._mu_d, self._sigma_d)
        emis = self._emission_pdf(o)

        if self.log_alpha_prev is None:
            fwd = self.pi * emis
        else:
            fwd = (self.log_alpha_prev @ self.A) * emis
        total = fwd.sum()
        if total < 1e-300:
            total = 1e-300
        fwd /= total
        self.log_alpha_prev = fwd

        self.tau = float(fwd[0] * self.low_value + fwd[1] * self.high_value)
        return self.tau


# --------------------------------------------------------------------------
# Baseline 3: Fixed threshold on rolling acceptance
# --------------------------------------------------------------------------


class FixedThresholdEstimator:
    """Two-bin trust estimate from a rolling window of acceptance rate.

    trust = `low_value` if mean acceptance over the last `window`
    decisions < `cutoff`, else `high_value`.

    Parameters
    ----------
    window : int
        Rolling window length.
    cutoff : float
        Acceptance-rate cutoff.
    low_value, high_value : float
        Output trust values.
    """

    def __init__(self, window: int = 5, cutoff: float = 0.60, low_value: float = 0.3, high_value: float = 0.75):
        self.window = window
        self.cutoff = cutoff
        self.low_value = low_value
        self.high_value = high_value
        self.reset()

    def reset(self):
        self._history: List[int] = []
        self.tau = self.high_value  # optimistic default before any data

    def state(self):
        return 0.0, 0.0, 0.0, self.tau

    def update(self, alpha: int, omega: int, dwell: float, dwell_calib: Sequence[float]):
        self._history.append(alpha)
        window = self._history[-self.window :]
        rate = float(np.mean(window)) if window else 1.0
        self.tau = self.low_value if rate < self.cutoff else self.high_value
        return self.tau
