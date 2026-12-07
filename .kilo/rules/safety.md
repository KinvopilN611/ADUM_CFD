# Safety and workflow

## Never touch
- `legacy/`, `results/`, `data/`, `tmp_case*/`, `test_case*/`, `scratch/`
- `*_state.json` files and `config/baseline.yaml` (ask first)
- Anything inside `.venv/`, `.git/`, `.kilo/worktrees/`

## Ask before
- Submitting SLURM jobs or running any HF/OpenFOAM evaluation
- Running anything longer than about a minute
- Adding dependencies or editing `requirements.txt`
- Deleting or renaming files
- Changing the design vector, fidelity split, or acquisition function

## Secrets and remote access
- No credentials, hostnames, passwords or SSH details in code, logs, or these files.
- Cluster access goes through the existing paramiko-based transfer code.
  Don't build alternatives.

## Working style
- Before editing, state what you will change and why. Prefer small diffs to rewrites.
- After a code change, run the relevant tests (`pytest tests/test_<area>.py -q`)
  and report the actual result. Don't claim success without running them.
- New code gets a test in `tests/`.
- If a request conflicts with these rules, say so instead of complying.
- Don't create new files in the project root. Put helpers in `scripts/` or `tools/`.