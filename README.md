# latent-trust-sim

Reproducible simulation study accompanying the manuscript **"A Lightweight
Latent Trust Estimator for Adaptive Explanation Delivery: A Simulation Study
of the Accuracy–Effort Trade-Off in Human–AI Decision Support."**

The package implements an online estimator of latent *operational* trust
computed from three passively observable interaction signals — recommendation
acceptance, override frequency and dwell time on the explanation panel — plus a
three-tier adaptive explanation policy and a complacency-detection rule. It
evaluates all of it against a generative agent-based simulation of a
multi-project engineering scheduling task.

## Install

```bash
git clone https://github.com/ydgawade/latent-trust-sim.git
cd latent-trust-sim
python -m pip install -e .
```

Requires Python 3.10+, numpy, scipy, pandas, matplotlib. No GPU, no network.

## Quickstart

```bash
python -m lts.cli run-all --seed 20260727
pytest -q
```

The full pipeline runs in about one minute on a single core and writes
`results/*.csv`, `results/RESULTS.md` and `figures/fig1..fig5` (PDF + PNG,
300 dpi).

## Reproducing the manuscript

Every table and figure in the article comes from one command:

```bash
python -m lts.cli run-all --seed 20260727
```

| Artifact in article | Produced by |
|---|---|
| Table 1 (latent-trust recovery) | `results/e1_recovery.csv` |
| Table 2 (three-arm policy comparison) | `results/e2_adaptive_vs_fixed.csv`, `results/e2_arm_summary.csv` |
| Table 3 (signal ablation, OLS refit) | `results/e3_degraded_signal.csv` |
| Train-selected hyperparameters | `results/e3a_train_grid.csv` |
| Fig. 1 (recovery scatter) | `figures/fig1_scatter.pdf` |
| Fig. 2 (per-persona trajectories) | `figures/fig2_trajectories.pdf` |
| Fig. 3 (hyperparameter surface) | `figures/fig3_ablation_heatmap.pdf` |
| Fig. 4 (threshold sensitivity) | `figures/fig4_threshold_sensitivity.pdf` |
| Fig. 5 (robustness sweep) | `figures/fig5_robustness.pdf` |

`results/RESULTS.md` collects every number in human-readable form.

## Layout

```
src/lts/estimators.py   Proposed estimator + Bayesian, two-state HMM (EM), fixed-threshold baselines
src/lts/simulator.py    Task environment, latent trust process, behaviour generation, complacency regime
src/lts/personas.py     Five persona archetypes and the population mixture
src/lts/policy.py       Three-tier explanation policy, violation rule, fixed and oracle-trust policies
src/lts/experiments.py  E1–E5
src/lts/figures.py      Publication figures
src/lts/cli.py          run-all entry point and RESULTS.md writer
tests/                  pytest suite
```

## Methodological notes

Two design choices are load-bearing and worth stating explicitly.

**The ground truth is not a re-expression of the estimator.** Latent trust
`T_t` evolves under a Rescorla–Wagner delta rule driven by *whether the
recommendation was correct*. The estimator is driven by *what the user did*.
The user's own acceptance, override and dwell behaviour never appear in the
`T_t` update, so recovery is a real inference problem rather than an identity.

**Complacency is a generative latent state, not a label on observed
behaviour.** Disengagement is a two-state Markov regime inside the simulator
that floors acceptance, suppresses dwell and degrades error detection. Scoring
the behavioural detector against a threshold on the same behaviour it consumes
would have been circular; scoring it against a hidden state is not. Detection
is evaluated at the event level with a ±2-step tolerance window.

Hyperparameters are selected by grid search on a 300-user training split and
frozen before evaluation on 700 held-out users. Nothing is selected on
held-out data.

## Scope and limitations

**This is a simulation study.** No human participants were involved, and no
result here is an empirical claim about human operators.

The synthetic-user generative model encodes assumptions drawn from the trust
and explainable-AI literature; it is **not** a validated model of human trust.
Four assumptions carry the most weight:

- Trust updating is symmetric in confirming and disconfirming evidence, whereas
  human trust is generally understood to erode faster than it accumulates.
- The coupling between explanation depth and error-detection probability
  generates the entire accuracy result, and its functional form is assumed.
- Dwell time is treated as an attention proxy; in deployment it also confounds
  interruption, multitasking and interface latency.
- Sessions are 30 steps, so nothing here speaks to trust dynamics over weeks of
  repeated use.

The estimator has not been related to any validated trust instrument. Human-
subject validation is specified in the manuscript and requires institutional
review board approval before any data collection; it has not been performed.

## Citation

```bibtex
@article{gawade2026latenttrust,
  author  = {Gawade, Yogesh D.},
  title   = {A Lightweight Latent Trust Estimator for Adaptive Explanation
             Delivery: A Simulation Study of the Accuracy--Effort Trade-Off in
             Human--AI Decision Support},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Under review}
}
```

## License

MIT. See [LICENSE](LICENSE).
