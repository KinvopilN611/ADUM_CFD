# Project: Multi-fidelity Bayesian optimization for competition wing design (master's thesis)

## Overview
Co-kriging (Kennedy-O'Hagan) multi-fidelity BO of a wing.
- Low fidelity (LF): AVL (`modules/avl_integration/`) and XFoil (`xfoil_runner.py`, `lf_evaluator.py`)
- High fidelity (HF): OpenFOAM (`modules/openfoam_runner/`) on a SLURM cluster
- A NiceGUI app (`app/`) wraps AoA sweep, GCI wizard and the MF optimization wizard

## Environment
- OS: Windows, working in PowerShell. Python venv is `.venv/`.
  Never use bash-only syntax (`&&`, `export`, `rm -rf`) in commands.
- Always use `pathlib.Path` for paths. Never hardcode `C:\...` or `/home/adum/...`.
- Remote (cluster) paths and local paths must never be mixed or joined.
- Dependencies are in `requirements.txt`. Ask before adding any.

## Commands
- Tests: `pytest tests/ -q` (run a single file while iterating: `pytest tests/test_x.py -q`)
- Run app: `python app/run_app.py`

## Design vector (9 params, NACA 4-digit wing)
semi_span, taper_ratio, twist_tip, sweep_LE, root_tc, root_max_camber,
root_camber_pos, tip_tc, tip_max_camber.
Do not add or remove parameters without asking.

## Where things live
- `multi_fidelity_campaign.py`: campaign loop (entry point of the BO)
- `lf_evaluator.py`, `xfoil_runner.py`, `stall_detector.py`: LF evaluation
- `synthetic_benchmark.py`: synthetic test problem for validating the BO
- `modules/openfoam_runner/`: case generation, STL handling, cluster submission, result extraction
- `modules/parametric_CAD/`, `modules/openvsp_export/`: geometry generation and export
- `modules/baseline_loader.py`, `config/baseline.yaml`: baseline wing definition
- `app/pages/`: one file per wizard (`aoa_sweep.py`, `gci_wizard.py`, `mf_optim.py`)
- `app/analysis/richardson.py`: GCI / Richardson extrapolation
- `scripts/`, `tools/`: one-off helpers and diagnostics, not part of the pipeline

## Off limits (read-only unless explicitly told otherwise)
- `legacy/`: old Fluent, Streamlit, XFLR5, OpenFOAM v1 code. Do not edit,
  import from, or copy patterns out of it. Fluent is not used any more.
- `results/`, `data/`, `tmp_case*/`, `test_case*/`, `scratch/`
- `*_state.json` in the root (app state files)
- `.venv/`, `.git/`, `.kilo/worktrees/`

## Rules
Detailed rules are in `.kilo/rules/`. Read the relevant file before a larger change.