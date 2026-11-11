# Bayesian optimization and surrogate rules

## Fidelity setup
- LF uses a fixed airfoil profile. It does not vary the NACA section.
- HF varies the section parameters (root_tc, root max camber and position, tip_tc, tip max camber).
- Do not change this split without asking.

## Co-kriging
- Never run co-kriging with fewer than `MIN_HF_FOR_COKRIGING` HF points (currently 5).
  Below that, fall back to the LF-based prediction with inflated uncertainty.
- Fit scalers on the right data. Never fit on LF and apply to HF without
  explicit justification.
- rho must be estimated on centered data.
- Keep the delta GP regularized when HF data is sparse.
- Treat any change touching rho, scaling, or the delta GP as high-risk: explain
  it before editing and say how you will verify it.

## Acquisition
- Expected improvement with a decaying xi schedule. Do not swap it silently.

## Diagnostics and reproducibility
- Per-iteration surrogate diagnostics (`get_diagnostics()` to CSV) must keep working.
- Set and log random seeds.
- Checkpoint and resume must keep working after any change to campaign state.

## Debugging approach
- If objective values degrade over BO iterations, inspect the surrogate state
  (HF count, rho, predictive variance) before touching optimizer settings.
- Validate surrogate changes on `synthetic_benchmark.py` first. Do not burn
  real CFD evaluations to test code.

## Stall and LF robustness
- `stall_detector.py` must never silently return a ceiling or default value.
  If detection fails, raise or log it.