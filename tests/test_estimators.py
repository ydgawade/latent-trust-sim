"""Real assertion tests for the estimator implementations."""

from __future__ import annotations

import numpy as np
import pytest

from lts.estimators import (
    BayesianTrustEstimator,
    FixedThresholdEstimator,
    HMMTrustEstimator,
    ProposedEstimator,
)


def test_proposed_estimator_bias_default_state():
    est = ProposedEstimator()
    assert est.tau == pytest.approx(0.50, abs=1e-9)
    ahat, ohat, dhat, tau = est.state()
    assert ahat == 0.0 and ohat == 0.0 and dhat == 0.0


def test_proposed_estimator_output_bounded():
    est = ProposedEstimator()
    rng = np.random.default_rng(0)
    dwell_calib = []
    for t in range(50):
        alpha = int(rng.random() < 0.5)
        omega = int((not alpha) and rng.random() < 0.3)
        dwell = float(rng.lognormal(1.0, 0.4))
        if t < 5:
            dwell_calib.append(dwell)
        tau = est.update(alpha=alpha, omega=omega, dwell=dwell, dwell_calib=dwell_calib)
        assert 0.0 <= tau <= 1.0


def test_proposed_estimator_high_acceptance_high_dwell_raises_trust():
    est = ProposedEstimator()
    dwell_calib = [1.0, 1.0, 1.0, 1.0, 1.0]
    tau0 = est.tau
    for _ in range(20):
        est.update(alpha=1, omega=0, dwell=5.0, dwell_calib=dwell_calib)
    assert est.tau > tau0


def test_proposed_estimator_override_lowers_trust():
    est = ProposedEstimator()
    dwell_calib = [1.0] * 5
    for _ in range(20):
        est.update(alpha=1, omega=0, dwell=3.0, dwell_calib=dwell_calib)
    tau_high = est.tau

    est2 = ProposedEstimator()
    for _ in range(20):
        est2.update(alpha=0, omega=1, dwell=0.3, dwell_calib=dwell_calib)
    tau_low = est2.tau

    assert tau_low < tau_high


def test_proposed_estimator_calibration_uses_first_five():
    est = ProposedEstimator(calib_window=5)
    dwell_calib = []
    for t in range(5):
        dwell_calib.append(2.0)
        est.update(alpha=1, omega=0, dwell=2.0, dwell_calib=dwell_calib)
    assert est._mu_d is not None
    assert est._mu_d == pytest.approx(2.0)


def test_bayesian_estimator_moves_toward_one_with_acceptance():
    est = BayesianTrustEstimator(a0=2.0, b0=2.0)
    tau0 = est.tau
    for _ in range(30):
        est.update(alpha=1, omega=0, dwell=1.0, dwell_calib=[])
    assert est.tau > tau0
    assert est.tau < 1.0  # never reaches exactly 1 with finite pseudo-counts


def test_bayesian_estimator_moves_toward_zero_with_override():
    est = BayesianTrustEstimator(a0=2.0, b0=2.0)
    tau0 = est.tau
    for _ in range(30):
        est.update(alpha=0, omega=1, dwell=1.0, dwell_calib=[])
    assert est.tau < tau0


def test_fixed_threshold_estimator_two_bins_only():
    est = FixedThresholdEstimator(window=5, cutoff=0.6, low_value=0.3, high_value=0.75)
    for _ in range(10):
        tau = est.update(alpha=0, omega=1, dwell=1.0, dwell_calib=[])
    assert tau == pytest.approx(0.3)
    est2 = FixedThresholdEstimator(window=5, cutoff=0.6, low_value=0.3, high_value=0.75)
    for _ in range(10):
        tau2 = est2.update(alpha=1, omega=0, dwell=1.0, dwell_calib=[])
    assert tau2 == pytest.approx(0.75)


def test_hmm_estimator_fits_and_produces_bounded_output():
    from lts.personas import sample_persona, default_persona_mixture
    from lts.simulator import SyntheticUser, TaskEnvironment
    from lts.policy import ExplanationPolicy

    rng_persona = np.random.default_rng(1)
    mixture = default_persona_mixture()
    sessions = []
    for i in range(15):
        persona = sample_persona(rng_persona, mixture)
        user_rng = np.random.default_rng(100 + i)
        env_rng = np.random.default_rng(200 + i)
        env = TaskEnvironment(env_rng, oracle_accuracy=0.84)
        user = SyntheticUser(user_id=i, persona=persona, rng=user_rng)
        policy = ExplanationPolicy()
        sessions.append(user.simulate_session(env, policy))

    hmm = HMMTrustEstimator(n_iter=5)
    hmm.fit(sessions)
    assert hmm.fitted
    hmm.reset_for_session(sessions[0])
    dwell_calib = [r.dwell for r in sessions[0].records[:5]]
    for rec in sessions[0].records:
        tau = hmm.update(alpha=rec.alpha, omega=rec.omega, dwell=rec.dwell, dwell_calib=dwell_calib)
        assert 0.0 <= tau <= 1.0
