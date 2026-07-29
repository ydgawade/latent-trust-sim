"""Persona archetypes for the synthetic-user population.

Each persona is a bundle of parameters that shift the *generative* process
governing a synthetic user's ground-truth latent trust ``T`` and the
conditional behavior model that produces observable signals (acceptance,
override, dwell). Personas are a modeling convenience for producing a
heterogeneous population with recognizable qualitative regimes
(well-calibrated, systematically biased, habitual, or noisy) -- they are
not claimed to be a validated taxonomy of real users. See the README
"Scope and limitations" section.

Notes
-----
Persona effects enter in two places:

1. The **prior disposition** ``d0`` (Beta-distributed) that seeds a user's
   baseline trust level before any evidence is observed.
2. Multiplicative/additive modifiers on the trust-update process and on
   the behavior-generation process (e.g., procedural users have a high
   floor on acceptance regardless of T; volatile users have amplified
   process noise).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class PersonaParams:
    """Parameters that define one persona archetype.

    Attributes
    ----------
    name : str
        Persona identifier.
    beta_prior_a, beta_prior_b : float
        Shape parameters of the Beta distribution from which each user's
        prior disposition ``d0`` (an offset applied to initial trust) is
        drawn.
    learning_rate_mult : float
        Multiplier on the Rescorla-Wagner learning rate that governs how
        fast ground-truth trust ``T`` responds to outcome feedback.
    noise_std_mult : float
        Multiplier on the autocorrelated process-noise standard deviation
        injected into the ``T`` trajectory.
    explanation_quality_mult : float
        Multiplier on the sensitivity of ``T`` to explanation quality
        (how much a good explanation on a correct call, or a bad
        explanation on an incorrect call, moves trust).
    procedural_accept_floor : float
        Minimum acceptance probability regardless of ``T`` (models
        rubber-stamping / automation complacency). Zero for non-procedural
        personas.
    skim_dwell_mult : float
        Multiplier applied to dwell time (less than 1 => skims panels
        regardless of explanation mode).
    detect_bonus : float
        Additive bonus (can be negative) to the probability of detecting
        an incorrect recommendation, layered on top of the explanation-mode
        base detection rate.
    weight : float
        Relative mixture weight (renormalized across the selected set of
        personas at population-construction time).
    """

    name: str
    beta_prior_a: float
    beta_prior_b: float
    learning_rate_mult: float
    noise_std_mult: float
    explanation_quality_mult: float
    procedural_accept_floor: float
    skim_dwell_mult: float
    detect_bonus: float
    weight: float


# Default persona bank. Mixture weights sum to 1.0 by construction in
# `default_persona_mixture`.
PERSONA_BANK: Dict[str, PersonaParams] = {
    "calibrated": PersonaParams(
        name="calibrated",
        beta_prior_a=5.0,
        beta_prior_b=5.0,
        learning_rate_mult=1.0,
        noise_std_mult=1.0,
        explanation_quality_mult=1.0,
        procedural_accept_floor=0.0,
        skim_dwell_mult=1.0,
        detect_bonus=0.0,
        weight=0.40,
    ),
    "over_truster": PersonaParams(
        name="over_truster",
        beta_prior_a=8.0,
        beta_prior_b=2.0,
        learning_rate_mult=0.6,
        noise_std_mult=0.8,
        explanation_quality_mult=0.7,
        procedural_accept_floor=0.05,
        skim_dwell_mult=0.85,
        detect_bonus=-0.10,
        weight=0.20,
    ),
    "under_truster": PersonaParams(
        name="under_truster",
        beta_prior_a=2.0,
        beta_prior_b=8.0,
        learning_rate_mult=0.6,
        noise_std_mult=0.8,
        explanation_quality_mult=1.1,
        procedural_accept_floor=0.0,
        skim_dwell_mult=1.15,
        detect_bonus=0.05,
        weight=0.15,
    ),
    "procedural": PersonaParams(
        name="procedural",
        beta_prior_a=6.0,
        beta_prior_b=4.0,
        learning_rate_mult=0.3,
        noise_std_mult=0.5,
        explanation_quality_mult=0.3,
        procedural_accept_floor=0.75,
        skim_dwell_mult=0.35,
        detect_bonus=-0.20,
        weight=0.15,
    ),
    "volatile": PersonaParams(
        name="volatile",
        beta_prior_a=4.0,
        beta_prior_b=4.0,
        learning_rate_mult=1.6,
        noise_std_mult=2.2,
        explanation_quality_mult=1.3,
        procedural_accept_floor=0.0,
        skim_dwell_mult=1.0,
        detect_bonus=0.0,
        weight=0.10,
    ),
}


def default_persona_mixture() -> Dict[str, float]:
    """Return the default persona mixture, renormalized to sum to 1."""
    total = sum(p.weight for p in PERSONA_BANK.values())
    return {name: p.weight / total for name, p in PERSONA_BANK.items()}


def sample_persona(rng: np.random.Generator, mixture: Dict[str, float] | None = None) -> PersonaParams:
    """Sample one persona according to a categorical mixture.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random generator (must be explicitly seeded upstream for
        reproducibility).
    mixture : dict, optional
        Mapping persona name -> probability. Defaults to
        `default_persona_mixture()`. Need not be pre-normalized.

    Returns
    -------
    PersonaParams
    """
    mixture = mixture or default_persona_mixture()
    names = list(mixture.keys())
    probs = np.array([mixture[n] for n in names], dtype=float)
    probs = probs / probs.sum()
    choice = rng.choice(len(names), p=probs)
    return PERSONA_BANK[names[choice]]
