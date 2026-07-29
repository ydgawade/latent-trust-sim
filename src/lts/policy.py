"""Explanation policy: trust-adaptive and fixed baselines, and the
trust-violation detection rule.

The adaptive policy wraps a `ProposedEstimator` (see `estimators.py`) and
selects among ``minimal``, ``standard``, ``detailed`` explanation modes
based on the estimator's current trust state, subject to a
violation-triggered override that forces a detailed explanation for one
step and flags the session.

`OracleTrustPolicy` implements the identical three-tier thresholding
rule but reads the simulator's ground-truth latent trust ``T_t`` (of the
previous step) instead of an estimate. This isolates whether any
accuracy/time trade-off found for the estimated-trust policy comes from
*estimation error* or from the policy rule itself: see E2 in
`experiments.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class ViolationRuleConfig:
    """Parameters of the trust-violation detection rule.

    Attributes
    ----------
    theta_a : float
        Acceptance-indicator threshold above which acceptance is
        considered "high".
    theta_d : float
        Dwell-indicator threshold below which dwell-derived engagement is
        considered "low".
    consecutive_required : int
        Number of consecutive violation steps required to trigger a
        forced-detailed recovery action.
    """

    theta_a: float = 0.80
    theta_d: float = 0.20
    consecutive_required: int = 3


class ExplanationPolicy:
    """Trust-adaptive explanation policy driven by `ProposedEstimator`.

    Parameters
    ----------
    tau_h : float
        Trust threshold above which the minimal explanation is selected.
    tau_l : float
        Trust threshold below which the detailed explanation is selected.
    estimator_kwargs : dict, optional
        Keyword arguments forwarded to `ProposedEstimator`.
    violation_cfg : ViolationRuleConfig, optional
        Violation-rule configuration.
    """

    def __init__(
        self,
        tau_h: float = 0.70,
        tau_l: float = 0.35,
        estimator_kwargs: Optional[dict] = None,
        violation_cfg: Optional[ViolationRuleConfig] = None,
    ):
        self.tau_h = tau_h
        self.tau_l = tau_l
        self.estimator_kwargs = estimator_kwargs or {}
        self.violation_cfg = violation_cfg or ViolationRuleConfig()
        self._violation_streak = 0
        self._force_next = False
        self.session_flagged = False
        self.violation_events: List[int] = []  # step indices where v_t == 1
        self.forced_steps: List[int] = []

    def make_estimator(self):
        from .estimators import ProposedEstimator

        self._violation_streak = 0
        self._force_next = False
        self.session_flagged = False
        self.violation_events = []
        self.forced_steps = []
        return ProposedEstimator(**self.estimator_kwargs)

    def choose_mode(self, t: int, estimator, dwell_calib: List[float], T_prev: Optional[float] = None) -> str:
        """Choose an explanation mode for step t.

        The estimator's *current* state (ahat, dhat from the previous
        step) determines the violation check and hence whether a forced
        detailed explanation takes precedence this step; otherwise the
        mode follows the smoothed trust estimate tau from the previous
        step (we do not have this step's tau yet since it depends on
        this step's own observation, mirroring an online deployment
        where the mode must be chosen before the behavior is observed).

        ``T_prev`` (ground-truth trust) is accepted for interface
        compatibility with `OracleTrustPolicy` but is unused here.
        """
        cfg = self.violation_cfg
        ahat, _, dhat, tau = estimator.state()

        v_t = int(ahat > cfg.theta_a and dhat < cfg.theta_d)
        if v_t:
            self.violation_events.append(t)
            self._violation_streak += 1
        else:
            self._violation_streak = 0

        force = self._force_next
        self._force_next = False
        if self._violation_streak >= cfg.consecutive_required:
            self._force_next = True
            self.session_flagged = True
            self._violation_streak = 0

        if force:
            self.forced_steps.append(t)
            return "detailed"

        if tau > self.tau_h:
            return "minimal"
        elif tau < self.tau_l:
            return "detailed"
        return "standard"

    def update(
        self,
        estimator,
        alpha: int,
        omega: int,
        dwell: float,
        dwell_calib: List[float],
        T_prev: Optional[float] = None,
    ):
        estimator.update(alpha=alpha, omega=omega, dwell=dwell, dwell_calib=dwell_calib)


class FixedPolicy:
    """Fixed explanation policy baseline: rotates modes independent of trust.

    Used for the E2 adaptive-vs-fixed A/B comparison. Still runs a
    `ProposedEstimator` internally (for logging / apples-to-apples
    downstream analysis) but that estimator's output does not influence
    mode selection.

    Parameters
    ----------
    rotation : list of str, optional
        Cyclic rotation of modes. Default cycles standard, minimal,
        standard, detailed to give a balanced fixed baseline.
    estimator_kwargs : dict, optional
        Forwarded to `ProposedEstimator` for logging purposes only.
    """

    def __init__(self, rotation: Optional[List[str]] = None, estimator_kwargs: Optional[dict] = None):
        self.rotation = rotation or ["standard", "minimal", "standard", "detailed"]
        self.estimator_kwargs = estimator_kwargs or {}
        self.session_flagged = False
        self.violation_events: List[int] = []
        self.forced_steps: List[int] = []

    def make_estimator(self):
        from .estimators import ProposedEstimator

        self.session_flagged = False
        self.violation_events = []
        self.forced_steps = []
        return ProposedEstimator(**self.estimator_kwargs)

    def choose_mode(self, t: int, estimator, dwell_calib: List[float], T_prev: Optional[float] = None) -> str:
        return self.rotation[t % len(self.rotation)]

    def update(
        self,
        estimator,
        alpha: int,
        omega: int,
        dwell: float,
        dwell_calib: List[float],
        T_prev: Optional[float] = None,
    ):
        estimator.update(alpha=alpha, omega=omega, dwell=dwell, dwell_calib=dwell_calib)


class OracleTrustPolicy:
    """Explanation policy using ground-truth latent trust instead of an estimate.

    Applies the *identical* three-tier thresholding rule and
    violation-triggered forced-detailed override as `ExplanationPolicy`,
    but the trust value driving both the tier decision and the
    violation check is the simulator's ground-truth ``T`` of the
    *previous* step (``T_prev``), not a smoothed estimate. This isolates
    whether any accuracy/time cost of the estimated-trust adaptive
    policy (vs. fixed) is attributable to *estimation error* rather than
    to the thresholding rule itself.

    Since there is no acceptance/dwell-based estimator driving mode
    choice, the violation rule here is evaluated on ``T_prev`` directly:
    a "violation" step is defined as ``T_prev < theta_d`` (oracle sees
    trust has genuinely dropped low), giving the closest oracle analogue
    of the estimated-trust violation rule. An internal `ProposedEstimator`
    is still stepped forward purely for logging / apples-to-apples
    downstream analysis (e.g. ahat/dhat diagnostics); it never influences
    mode selection.

    Parameters
    ----------
    tau_h, tau_l : float
        Same semantics as `ExplanationPolicy`, but applied to
        ground-truth ``T_prev`` rather than the estimate ``tau``.
    estimator_kwargs : dict, optional
        Forwarded to the internal (non-driving) `ProposedEstimator`.
    violation_cfg : ViolationRuleConfig, optional
        Violation-rule configuration; ``theta_a`` is unused (kept for
        interface parity) and ``theta_d`` is applied directly to
        ``T_prev``.
    """

    def __init__(
        self,
        tau_h: float = 0.70,
        tau_l: float = 0.35,
        estimator_kwargs: Optional[dict] = None,
        violation_cfg: Optional[ViolationRuleConfig] = None,
    ):
        self.tau_h = tau_h
        self.tau_l = tau_l
        self.estimator_kwargs = estimator_kwargs or {}
        self.violation_cfg = violation_cfg or ViolationRuleConfig()
        self._violation_streak = 0
        self._force_next = False
        self.session_flagged = False
        self.violation_events: List[int] = []
        self.forced_steps: List[int] = []

    def make_estimator(self):
        from .estimators import ProposedEstimator

        self._violation_streak = 0
        self._force_next = False
        self.session_flagged = False
        self.violation_events = []
        self.forced_steps = []
        return ProposedEstimator(**self.estimator_kwargs)

    def choose_mode(self, t: int, estimator, dwell_calib: List[float], T_prev: Optional[float] = None) -> str:
        """Choose an explanation mode using ground-truth T_prev.

        At t == 0 there is no previous ground-truth step yet; in that
        case we fall back to "standard" (a neutral default), matching
        the spirit of the estimated-trust policy's neutral prior tau=b.
        """
        cfg = self.violation_cfg
        t_ref = T_prev if T_prev is not None else 0.5

        v_t = int(t_ref < cfg.theta_d)
        if v_t:
            self.violation_events.append(t)
            self._violation_streak += 1
        else:
            self._violation_streak = 0

        force = self._force_next
        self._force_next = False
        if self._violation_streak >= cfg.consecutive_required:
            self._force_next = True
            self.session_flagged = True
            self._violation_streak = 0

        if force:
            self.forced_steps.append(t)
            return "detailed"

        if t_ref > self.tau_h:
            return "minimal"
        elif t_ref < self.tau_l:
            return "detailed"
        return "standard"

    def update(
        self,
        estimator,
        alpha: int,
        omega: int,
        dwell: float,
        dwell_calib: List[float],
        T_prev: Optional[float] = None,
    ):
        # The internal estimator is stepped forward for logging purposes
        # only; it does not drive mode selection for this policy.
        estimator.update(alpha=alpha, omega=omega, dwell=dwell, dwell_calib=dwell_calib)
