"""Experiment pipeline: E1 (recovery), E2 (adaptive-estimated / adaptive-oracle
/ fixed), E3 (ablation), E4 (threshold sensitivity), E5 (robustness to
recommender accuracy).

Pipeline ordering matters for correctness (see FIX 3 in the project
task): E3a's grid search runs on the TRAIN split first and selects a
single hyperparameter configuration (beta, w_a, w_d, w_o) by minimum
MAE; that train-selected configuration is then used for the "Proposed"
estimator everywhere else (E1, E2's internal logging estimator, E4, E5)
evaluated on the HELD-OUT split. Hyperparameters are never selected on
held-out data.

All experiments operate on simulated `UserSession` objects produced by
`simulator.SyntheticUser.simulate_session`. Every experiment writes a CSV
to `results/` and the CLI aggregates outputs into `results/RESULTS.md`.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .estimators import BayesianTrustEstimator, FixedThresholdEstimator, HMMTrustEstimator, ProposedEstimator
from .personas import default_persona_mixture, sample_persona
from .policy import ExplanationPolicy, FixedPolicy, OracleTrustPolicy, ViolationRuleConfig
from .simulator import SyntheticUser, TaskEnvironment, make_population

N_TRAIN_USERS = 300
N_HELDOUT_USERS = 700


# --------------------------------------------------------------------------
# Population construction
# --------------------------------------------------------------------------


@dataclass
class Population:
    train_sessions_adaptive: List
    heldout_sessions_adaptive: List
    train_sessions_fixed: List
    heldout_sessions_fixed: List
    train_personas: List[str]
    heldout_personas: List[str]
    train_sessions_oracle: List = field(default_factory=list)
    heldout_sessions_oracle: List = field(default_factory=list)


def build_population(
    seed: int,
    n_train: int = N_TRAIN_USERS,
    n_heldout: int = N_HELDOUT_USERS,
    oracle_accuracy: float = 0.84,
    policy_kwargs: Dict | None = None,
    include_oracle_arm: bool = False,
) -> Population:
    """Simulate the train/held-out user population under the adaptive
    (estimated-trust), fixed, and (optionally) oracle-trust explanation
    policies.

    Each policy arm gets its own independently seeded set of users of
    the same size and persona-mixture distribution (paired design: same
    population *distribution*, independent draws per arm), which is the
    correct design for an A/B/C comparison over the same population.

    Parameters
    ----------
    include_oracle_arm : bool
        If True, also simulate an `OracleTrustPolicy` arm (used by E2's
        three-arm comparison). Skipped by default since most callers
        (E1, E4, E5) don't need it.
    """
    policy_kwargs = policy_kwargs or {}
    rng_persona = np.random.default_rng(seed)
    mixture = default_persona_mixture()

    total = n_train + n_heldout

    def _simulate_set(base_seed: int, policy_factory):
        sessions = []
        personas = []
        for i in range(total):
            user_rng = np.random.default_rng(base_seed * 1_000_003 + i)
            persona = sample_persona(rng_persona if False else np.random.default_rng(seed * 97 + i), mixture)
            env_rng = np.random.default_rng(base_seed * 7 + i + 500_000)
            env = TaskEnvironment(env_rng, oracle_accuracy=oracle_accuracy)
            user = SyntheticUser(user_id=i, persona=persona, rng=user_rng)
            policy = policy_factory()
            session = user.simulate_session(env, policy)
            session.session_flagged = getattr(policy, "session_flagged", False)
            session.violation_events = list(getattr(policy, "violation_events", []))
            sessions.append(session)
            personas.append(persona.name)
        return sessions, personas

    adaptive_sessions, personas_a = _simulate_set(seed * 11 + 1, lambda: ExplanationPolicy(**policy_kwargs))
    fixed_sessions, personas_f = _simulate_set(seed * 13 + 2, lambda: FixedPolicy())

    oracle_sessions: List = []
    if include_oracle_arm:
        oracle_sessions, _ = _simulate_set(seed * 17 + 3, lambda: OracleTrustPolicy(**policy_kwargs))

    return Population(
        train_sessions_adaptive=adaptive_sessions[:n_train],
        heldout_sessions_adaptive=adaptive_sessions[n_train:],
        train_sessions_fixed=fixed_sessions[:n_train],
        heldout_sessions_fixed=fixed_sessions[n_train:],
        train_personas=personas_a[:n_train],
        heldout_personas=personas_a[n_train:],
        train_sessions_oracle=oracle_sessions[:n_train] if oracle_sessions else [],
        heldout_sessions_oracle=oracle_sessions[n_train:] if oracle_sessions else [],
    )


# --------------------------------------------------------------------------
# Estimator runners
# --------------------------------------------------------------------------


def run_estimator_on_session(estimator, session) -> np.ndarray:
    """Run a fresh copy of an estimator over one session; return tau_t series."""
    estimator.reset()
    if isinstance(estimator, HMMTrustEstimator):
        estimator.reset_for_session(session)
    taus = np.zeros(len(session.records))
    dwell_calib: List[float] = []
    for t, rec in enumerate(session.records):
        if t < 5:
            dwell_calib.append(rec.dwell)
        estimator.update(alpha=rec.alpha, omega=rec.omega, dwell=rec.dwell, dwell_calib=dwell_calib)
        taus[t] = estimator.tau
    return taus


def time_estimator_step(estimator, session, n_repeats: int = 20) -> float:
    """Measure single-core per-step wall-clock latency in milliseconds."""
    dwell_calib = [r.dwell for r in session.records[:5]]
    rec = session.records[10] if len(session.records) > 10 else session.records[0]
    estimator.reset()
    if isinstance(estimator, HMMTrustEstimator):
        estimator.reset_for_session(session)
        # warm up filter state
        for r in session.records[:10]:
            estimator.update(alpha=r.alpha, omega=r.omega, dwell=r.dwell, dwell_calib=dwell_calib)

    start = time.perf_counter()
    for _ in range(n_repeats):
        estimator.update(alpha=rec.alpha, omega=rec.omega, dwell=rec.dwell, dwell_calib=dwell_calib)
    elapsed = time.perf_counter() - start
    return (elapsed / n_repeats) * 1000.0


def make_estimators(hmm_fit_sessions=None, proposed_kwargs: Dict | None = None) -> Dict[str, object]:
    """Construct the estimator dict used across experiments.

    Parameters
    ----------
    proposed_kwargs : dict, optional
        Hyperparameters for `ProposedEstimator`. Should be the
        train-selected configuration from `e3a_grid_search` (FIX 3);
        defaults to the class defaults only if not provided.
    """
    proposed_kwargs = proposed_kwargs or {}
    ests = {
        "Proposed": ProposedEstimator(**proposed_kwargs),
        "Bayesian": BayesianTrustEstimator(),
        "HMM": HMMTrustEstimator(),
        "FixedThreshold": FixedThresholdEstimator(),
    }
    if hmm_fit_sessions is not None:
        ests["HMM"].fit(hmm_fit_sessions)
    return ests


# --------------------------------------------------------------------------
# E3a: Ablation grid search on TRAIN -- selects hyperparameters (FIX 3)
# --------------------------------------------------------------------------


def e3a_grid_search(pop: Population, results_dir: Path) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Grid search over (beta, w_a, w_d, w_o) on the TRAIN split only.

    Returns the full grid (evaluated on TRAIN) and the argmin-MAE
    configuration, which is the single hyperparameter set used for the
    Proposed estimator everywhere else in the pipeline (E1, E2, E4, E5),
    always evaluated on the HELD-OUT split. This is the train/held-out
    separation required so that hyperparameter selection does not leak
    information from the evaluation data.
    """
    betas = [0.5, 0.6, 0.7, 0.8, 0.9]
    weight_triples = [
        (0.45, 0.25, 0.30),
        (0.50, 0.20, 0.30),
        (0.40, 0.30, 0.30),
        (0.35, 0.35, 0.30),
        (0.50, 0.25, 0.25),
        (0.45, 0.30, 0.25),
        (0.40, 0.25, 0.35),
        (0.55, 0.20, 0.25),
        (0.30, 0.40, 0.30),
    ]

    train = pop.train_sessions_adaptive
    y_true = np.concatenate([s.T_traj for s in train])

    rows = []
    for beta in betas:
        for (w_a, w_d, w_o) in weight_triples:
            est = ProposedEstimator(beta=beta, w_a=w_a, w_d=w_d, w_o=w_o, b=0.50)
            preds = [run_estimator_on_session(est, session) for session in train]
            y_est = np.concatenate(preds)
            mae = float(np.mean(np.abs(y_true - y_est)))
            rmse = float(np.sqrt(np.mean((y_true - y_est) ** 2)))
            rows.append({"beta": beta, "w_a": w_a, "w_d": w_d, "w_o": w_o, "b": 0.50, "MAE": mae, "RMSE": rmse})
    grid_df = pd.DataFrame(rows)
    grid_df.to_csv(results_dir / "e3a_train_grid.csv", index=False)

    best_row = grid_df.sort_values("MAE").iloc[0]
    selected = {
        "beta": float(best_row["beta"]),
        "w_a": float(best_row["w_a"]),
        "w_d": float(best_row["w_d"]),
        "w_o": float(best_row["w_o"]),
        "b": float(best_row["b"]),
    }
    return grid_df, selected


# --------------------------------------------------------------------------
# E1: Recovery of latent trust
# --------------------------------------------------------------------------


def e1_recovery(pop: Population, results_dir: Path, proposed_kwargs: Dict | None = None) -> pd.DataFrame:
    estimators = make_estimators(hmm_fit_sessions=pop.train_sessions_adaptive, proposed_kwargs=proposed_kwargs)

    rows = []
    for name, est in estimators.items():
        all_true, all_est = [], []
        latencies = []
        for session in pop.heldout_sessions_adaptive:
            taus = run_estimator_on_session(est, session)
            all_true.append(session.T_traj)
            all_est.append(taus)
            latencies.append(time_estimator_step(est, session))
        y_true = np.concatenate(all_true)
        y_est = np.concatenate(all_est)
        mae = float(np.mean(np.abs(y_true - y_est)))
        rmse = float(np.sqrt(np.mean((y_true - y_est) ** 2)))
        r, p = stats.pearsonr(y_true, y_est)
        rows.append(
            {
                "estimator": name,
                "MAE": mae,
                "RMSE": rmse,
                "pearson_r": float(r),
                "pearson_p": float(p),
                "mean_latency_ms": float(np.mean(latencies)),
                "n_points": len(y_true),
            }
        )
    df = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    df.to_csv(results_dir / "e1_recovery.csv", index=False)

    # Save raw scatter data for the Proposed estimator (for fig1)
    est = estimators["Proposed"]
    scatter_true, scatter_est = [], []
    for session in pop.heldout_sessions_adaptive:
        taus = run_estimator_on_session(est, session)
        scatter_true.append(session.T_traj)
        scatter_est.append(taus)
    scatter_df = pd.DataFrame(
        {"T_true": np.concatenate(scatter_true), "tau_est": np.concatenate(scatter_est)}
    )
    scatter_df.to_csv(results_dir / "e1_scatter_proposed.csv", index=False)
    return df


# --------------------------------------------------------------------------
# E2: Adaptive-estimated vs. adaptive-oracle vs. fixed explanation policy
# --------------------------------------------------------------------------


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if pooled_std < 1e-12:
        return 0.0
    return float((x.mean() - y.mean()) / pooled_std)


def mean_ci(x: np.ndarray, conf: float = 0.95) -> Tuple[float, float, float]:
    m = float(np.mean(x))
    se = stats.sem(x)
    h = se * stats.t.ppf((1 + conf) / 2.0, len(x) - 1)
    return m, m - h, m + h


def _pairwise_stats(a: np.ndarray, b: np.ndarray, label_a: str, label_b: str, metric_name: str) -> dict:
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    d = cohens_d(a, b)
    m_a, lo_a, hi_a = mean_ci(a)
    m_b, lo_b, hi_b = mean_ci(b)
    diff = m_a - m_b
    se_diff = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    diff_lo = diff - 1.96 * se_diff
    diff_hi = diff + 1.96 * se_diff
    return {
        "metric": metric_name,
        "comparison": f"{label_a}_vs_{label_b}",
        f"mean_{label_a}": m_a,
        f"ci95_{label_a}_lo": lo_a,
        f"ci95_{label_a}_hi": hi_a,
        f"mean_{label_b}": m_b,
        f"ci95_{label_b}_lo": lo_b,
        f"ci95_{label_b}_hi": hi_b,
        "difference": diff,
        "diff_ci95_lo": diff_lo,
        "diff_ci95_hi": diff_hi,
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "cohens_d": d,
        f"n_{label_a}": len(a),
        f"n_{label_b}": len(b),
    }


def e2_adaptive_vs_fixed(pop: Population, results_dir: Path) -> pd.DataFrame:
    """Three-arm E2 comparison: adaptive-estimated / adaptive-oracle / fixed.

    Requires `pop` to have been built with `include_oracle_arm=True`.
    Reports task_accuracy, mean_time_per_decision_s, and
    n_detailed_explanations for each arm, plus pairwise t-tests, Cohen's
    d, and 95% CIs for: adaptive-estimated vs fixed, adaptive-oracle vs
    fixed, and adaptive-estimated vs adaptive-oracle.
    """
    arms = {
        "adaptive_estimated": pop.heldout_sessions_adaptive,
        "adaptive_oracle": pop.heldout_sessions_oracle,
        "fixed": pop.heldout_sessions_fixed,
    }
    if not arms["adaptive_oracle"]:
        raise ValueError("Population must be built with include_oracle_arm=True for E2.")

    metrics = {
        "task_accuracy": {name: np.array([s.accuracy for s in sessions]) for name, sessions in arms.items()},
        "mean_time_per_decision_s": {name: np.array([s.mean_time for s in sessions]) for name, sessions in arms.items()},
        "n_detailed_explanations": {name: np.array([s.n_detailed for s in sessions]) for name, sessions in arms.items()},
    }

    # Per-arm summary rows
    summary_rows = []
    for metric_name, arm_vals in metrics.items():
        for arm_name, vals in arm_vals.items():
            m, lo, hi = mean_ci(vals)
            summary_rows.append(
                {"metric": metric_name, "arm": arm_name, "mean": m, "ci95_lo": lo, "ci95_hi": hi, "n": len(vals)}
            )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "e2_arm_summary.csv", index=False)

    # Pairwise comparisons
    comparison_rows = []
    pairs = [
        ("adaptive_estimated", "fixed"),
        ("adaptive_oracle", "fixed"),
        ("adaptive_estimated", "adaptive_oracle"),
    ]
    for metric_name, arm_vals in metrics.items():
        for label_a, label_b in pairs:
            comparison_rows.append(_pairwise_stats(arm_vals[label_a], arm_vals[label_b], label_a, label_b, metric_name))
    df = pd.DataFrame(comparison_rows)
    df.to_csv(results_dir / "e2_adaptive_vs_fixed.csv", index=False)
    return df


# --------------------------------------------------------------------------
# E3b: Degraded-signal ablation with per-config OLS refit (FIX 2)
# --------------------------------------------------------------------------


def _smoothed_indicators(session, beta: float, calib_window: int = 5) -> Dict[str, np.ndarray]:
    """Compute the smoothed ahat/ohat/dhat indicator trajectories for a
    session at a given beta (no weights/bias applied), reusing the exact
    smoothing + dwell-calibration logic in `ProposedEstimator` so the
    regressors used for OLS refit are identical to what the estimator
    would compute online.
    """
    est = ProposedEstimator(beta=beta, w_a=0.0, w_d=0.0, w_o=0.0, b=0.0, calib_window=calib_window)
    est.reset()
    dwell_calib: List[float] = []
    ahat_series, ohat_series, dhat_series = [], [], []
    for t, rec in enumerate(session.records):
        if t < calib_window:
            dwell_calib.append(rec.dwell)
        est.update(alpha=rec.alpha, omega=rec.omega, dwell=rec.dwell, dwell_calib=dwell_calib)
        ahat_series.append(est.ahat)
        ohat_series.append(est.ohat)
        dhat_series.append(est.dhat)
    return {
        "ahat": np.array(ahat_series),
        "ohat": np.array(ohat_series),
        "dhat": np.array(dhat_series),
    }


# Degraded-signal ablation configs: which smoothed indicators are used by
# each configuration ("full_model" uses all three).
_E3B_CONFIG_REGRESSORS = {
    "acceptance_only": ["ahat"],
    "acceptance_plus_dwell": ["ahat", "dhat"],
    "acceptance_plus_override": ["ahat", "ohat"],
    "full_model": ["ahat", "dhat", "ohat"],
}


def _ols_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ordinary least squares with intercept: returns [intercept, coef...]."""
    X_design = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(X_design, y, rcond=None)
    return coef


def e3b_degraded_signal(pop: Population, results_dir: Path, beta: float = 0.8) -> pd.DataFrame:
    """Degraded-signal ablation with weights refit by OLS on TRAIN,
    evaluated on HELD-OUT (FIX 2).

    For each config, the smoothed indicators it uses are regressed
    (ordinary least squares, with intercept) against ground-truth T on
    the TRAIN split; the fitted coefficients are then applied to the
    HELD-OUT split's indicator trajectories (no refitting on held-out
    data) to produce predictions, whose MAE/RMSE/Pearson r are reported.
    This measures the *information content* of each signal subset rather
    than a parameter mismatch against full-model weights.
    """
    train = pop.train_sessions_adaptive
    heldout = pop.heldout_sessions_adaptive

    y_train = np.concatenate([s.T_traj for s in train])
    y_heldout = np.concatenate([s.T_traj for s in heldout])

    train_indicators = [_smoothed_indicators(s, beta=beta) for s in train]
    heldout_indicators = [_smoothed_indicators(s, beta=beta) for s in heldout]

    rows = []
    for cfg_name, regressor_names in _E3B_CONFIG_REGRESSORS.items():
        X_train = np.column_stack(
            [np.concatenate([ind[name] for ind in train_indicators]) for name in regressor_names]
        )
        coef = _ols_fit(X_train, y_train)  # [intercept, coef_for_each_regressor...]
        intercept = coef[0]
        weights = coef[1:]

        X_heldout = np.column_stack(
            [np.concatenate([ind[name] for ind in heldout_indicators]) for name in regressor_names]
        )
        y_pred = np.clip(intercept + X_heldout @ weights, 0.0, 1.0)

        mae = float(np.mean(np.abs(y_heldout - y_pred)))
        rmse = float(np.sqrt(np.mean((y_heldout - y_pred) ** 2)))
        r, _ = stats.pearsonr(y_heldout, y_pred)

        row = {
            "config": cfg_name,
            "beta": beta,
            "regressors": ",".join(regressor_names),
            "intercept_b": float(intercept),
            "MAE": mae,
            "RMSE": rmse,
            "pearson_r": float(r),
        }
        # Record fitted coefficients by name for the RESULTS.md table.
        for name, w in zip(regressor_names, weights):
            row[f"coef_{name}"] = float(w)
        rows.append(row)

    degraded_df = pd.DataFrame(rows)
    degraded_df.to_csv(results_dir / "e3_degraded_signal.csv", index=False)
    return degraded_df


# --------------------------------------------------------------------------
# E4: Sensitivity of violation thresholds against sustained ground-truth
# disengagement episodes, event-level matching (FIX 1)
# --------------------------------------------------------------------------


def _events_from_binary(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return list of (start, end_inclusive) index pairs for contiguous
    True runs in a 1-D boolean array."""
    events = []
    in_run = False
    start = 0
    for i, v in enumerate(mask):
        if v and not in_run:
            in_run = True
            start = i
        elif not v and in_run:
            in_run = False
            events.append((start, i - 1))
    if in_run:
        events.append((start, len(mask) - 1))
    return events


def _event_level_match(pred_mask: np.ndarray, true_mask: np.ndarray, tolerance: int = 2) -> Tuple[int, int, int]:
    """Event-level TP/FP/FN with a +/- tolerance window.

    Contiguous runs of `pred_mask` form predicted events; contiguous
    runs of `true_mask` form true events. A predicted event is a TP if
    its index range overlaps or comes within `tolerance` steps of at
    least one true event (each true event can only be matched once);
    otherwise it's a FP. Any true event with no matching predicted event
    is a FN.
    """
    pred_events = _events_from_binary(pred_mask)
    true_events = _events_from_binary(true_mask)

    matched_true = set()
    tp = 0
    fp = 0
    for (ps, pe) in pred_events:
        found = None
        for ti, (ts, te) in enumerate(true_events):
            if ti in matched_true:
                continue
            # overlap or within tolerance
            if ps <= te + tolerance and pe >= ts - tolerance:
                found = ti
                break
        if found is not None:
            matched_true.add(found)
            tp += 1
        else:
            fp += 1
    fn = len(true_events) - len(matched_true)
    return tp, fp, fn


def e4_threshold_sensitivity(seed: int, oracle_accuracy: float, results_dir: Path, n_users: int = 500) -> pd.DataFrame:
    theta_a_grid = [0.70, 0.75, 0.80, 0.85, 0.90]
    theta_d_grid = [0.10, 0.15, 0.20, 0.25, 0.30]

    mixture = default_persona_mixture()

    # Pre-simulate a fixed set of sessions (behavior identical across theta
    # settings -- thresholds only affect *detection*, not the underlying
    # simulated behavior, so we simulate once under a neutral adaptive
    # policy with a reference threshold and reuse the behavior +
    # disengagement-episode ground truth for every grid cell, recomputing
    # v_t analytically from the recorded ahat/dhat trajectories).
    sessions = []
    ahat_traj_all = []
    dhat_traj_all = []
    for i in range(n_users):
        persona = sample_persona(np.random.default_rng(seed * 31 + i), mixture)
        user_rng = np.random.default_rng(seed * 41 + i)
        env_rng = np.random.default_rng(seed * 43 + i)
        env = TaskEnvironment(env_rng, oracle_accuracy=oracle_accuracy)
        user = SyntheticUser(user_id=i, persona=persona, rng=user_rng)
        policy = ExplanationPolicy(violation_cfg=ViolationRuleConfig(theta_a=0.80, theta_d=0.20))
        session = user.simulate_session(env, policy)
        sessions.append(session)

        # recompute ahat, dhat trajectories with the *reference* estimator
        # (weights/beta fixed) so they can be reused for all threshold cells
        est = ProposedEstimator()
        est.reset()
        dwell_calib: List[float] = []
        ahat_series, dhat_series = [], []
        for t, rec in enumerate(session.records):
            if t < 5:
                dwell_calib.append(rec.dwell)
            est.update(alpha=rec.alpha, omega=rec.omega, dwell=rec.dwell, dwell_calib=dwell_calib)
            ahat_series.append(est.ahat)
            dhat_series.append(est.dhat)
        ahat_traj_all.append(np.array(ahat_series))
        dhat_traj_all.append(np.array(dhat_series))

    ground_truth_episodes = [s.disengagement_episodes for s in sessions]
    mean_episodes_per_session = float(
        np.mean([len(_events_from_binary(gt)) for gt in ground_truth_episodes])
    )

    rows = []
    for theta_a in theta_a_grid:
        for theta_d in theta_d_grid:
            # step-level counts (kept for reference / diagnostics)
            step_tp = step_fp = step_fn = step_tn = 0
            detection_count = 0
            recovered = 0
            total_flag_sessions = 0

            event_tp = event_fp = event_fn = 0

            for ahat_series, dhat_series, gt in zip(ahat_traj_all, dhat_traj_all, ground_truth_episodes):
                v = (ahat_series > theta_a) & (dhat_series < theta_d)
                detection_count += int(v.sum())
                step_tp += int(np.sum(v & gt))
                step_fp += int(np.sum(v & (~gt)))
                step_fn += int(np.sum((~v) & gt))
                step_tn += int(np.sum((~v) & (~gt)))

                tp_i, fp_i, fn_i = _event_level_match(v, gt, tolerance=2)
                event_tp += tp_i
                event_fp += fp_i
                event_fn += fn_i

                # Recovery: among steps flagged as violations, fraction
                # where dhat rises back above theta_d within 3 steps
                # (models "recovery" after forced detailed explanation).
                flagged_idx = np.where(v)[0]
                if len(flagged_idx) > 0:
                    total_flag_sessions += 1
                    recovered_this = 0
                    for idx in flagged_idx:
                        window = dhat_series[idx : idx + 4]
                        if np.any(window > theta_d):
                            recovered_this += 1
                    recovered += recovered_this / len(flagged_idx)

            precision = event_tp / (event_tp + event_fp) if (event_tp + event_fp) > 0 else float("nan")
            recall = event_tp / (event_tp + event_fn) if (event_tp + event_fn) > 0 else float("nan")
            f1 = (
                2 * precision * recall / (precision + recall)
                if (not np.isnan(precision) and not np.isnan(recall) and (precision + recall) > 0)
                else float("nan")
            )
            recovery_rate = recovered / total_flag_sessions if total_flag_sessions > 0 else float("nan")
            rows.append(
                {
                    "theta_a": theta_a,
                    "theta_d": theta_d,
                    "detection_count": detection_count,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "recovery_rate": recovery_rate,
                    "event_tp": event_tp,
                    "event_fp": event_fp,
                    "event_fn": event_fn,
                    "step_tp": step_tp,
                    "step_fp": step_fp,
                    "step_fn": step_fn,
                    "step_tn": step_tn,
                    "mean_gt_episodes_per_session": mean_episodes_per_session,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "e4_threshold_sensitivity.csv", index=False)
    return df


# --------------------------------------------------------------------------
# E5: Robustness to recommender accuracy
# --------------------------------------------------------------------------


def e5_robustness(
    seed: int,
    results_dir: Path,
    n_train: int = 150,
    n_heldout: int = 350,
    proposed_kwargs: Dict | None = None,
) -> pd.DataFrame:
    accuracies = [0.60, 0.70, 0.84, 0.95]
    rows = []
    for acc in accuracies:
        pop = build_population(seed=seed + int(acc * 1000), n_train=n_train, n_heldout=n_heldout, oracle_accuracy=acc)

        estimators = make_estimators(hmm_fit_sessions=pop.train_sessions_adaptive, proposed_kwargs=proposed_kwargs)
        y_true = np.concatenate([s.T_traj for s in pop.heldout_sessions_adaptive])
        for name, est in estimators.items():
            preds = [run_estimator_on_session(est, s) for s in pop.heldout_sessions_adaptive]
            y_est = np.concatenate(preds)
            mae = float(np.mean(np.abs(y_true - y_est)))
            rows.append({"oracle_accuracy": acc, "estimator": name, "MAE": mae})

        acc_a = np.array([s.accuracy for s in pop.heldout_sessions_adaptive])
        acc_f = np.array([s.accuracy for s in pop.heldout_sessions_fixed])
        delta = float(acc_a.mean() - acc_f.mean())
        t_stat, p_val = stats.ttest_ind(acc_a, acc_f, equal_var=False)
        rows.append(
            {
                "oracle_accuracy": acc,
                "estimator": "ADAPTIVE_VS_FIXED_DELTA",
                "MAE": np.nan,
                "accuracy_adaptive": float(acc_a.mean()),
                "accuracy_fixed": float(acc_f.mean()),
                "accuracy_delta": delta,
                "p_value": float(p_val),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "e5_robustness.csv", index=False)
    return df
