# CFD conventions

## Solver choices (decided, do not revisit)
- HF is OpenFOAM only. LF is AVL (plus XFoil for airfoil sections).
- Do not write new Fluent or ANSYS code.

## Turbulence and mesh
- Turbulence model is k-ω SST. Valid wall treatments are y+ ≤ 1 (fully resolved)
  or y+ ≥ 100 (wall functions). Never suggest y+ of 30 to 60, except for the
  local `COMPUTE_PROFILE=local` wall-function profile, which is frozen at y+ = 50.
- Never hardcode cell counts, refinement levels or inflation-layer settings.
  They come from config or from the mesh generator's parameters.
- A mesh change is only "done" when you have reported: final cell count vs
  target, boundary-layer coverage, and surface resolution on the wing.
- Check that function defaults match their docstrings when touching mesh code.
  (Known past bug: a default of 3.0 against a documented 1.20 for the layer
  inflation factor.)
- STL patches are split into `wing_surface` and `wing_root`. Keep that naming.

## Convergence
- Judge convergence by force-coefficient history over a window, not by
  residuals alone and not by a single value.
- Flow with separation can be unsteady. Don't treat oscillation as failure
  without checking its amplitude.

## GCI
- Mesh sequences must keep a constant refinement ratio.
- Report observed order of convergence along with the GCI, and flag it when the
  observed order is far from the formal order.

## Units
- SI everywhere internally. Convert only at the UI boundary.
- Keep case generation deterministic: the same inputs must produce identical case files.