"""Print the planned V10/V14 mesh-ranking test; this script performs no actions.

Example:
    python scripts/plan_mesh_ranking_test.py --aoa-deg 4.0
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Tuple

import yaml


ROOT = Path(__file__).resolve().parents[1]
BASELINE_CONFIG = ROOT / "config" / "baseline.yaml"

PARAM_NAMES = (
    "semi_span",
    "taper_ratio",
    "twist_tip",
    "sweep_LE",
    "root_tc",
    "root_max_camber",
    "root_camber_pos",
    "tip_tc",
    "tip_max_camber",
)

VARIANTS = ("V10", "V14")


def load_planning_bounds() -> Tuple[list[Tuple[str, float]], Dict[str, Tuple[float, float]]]:
    data = yaml.safe_load(BASELINE_CONFIG.read_text(encoding="utf-8"))
    baseline = data["baseline_params"]
    fraction = float(data["bound_fraction"])
    physical = data["physical_constraints"]

    bounds: Dict[str, Tuple[float, float]] = {}
    for name in PARAM_NAMES:
        center = float(baseline[name])
        lower = center * (1.0 - fraction)
        upper = center * (1.0 + fraction)
        phys_lower, phys_upper = map(float, physical[name])
        bounds[name] = (max(lower, phys_lower), min(upper, phys_upper))

    baseline_vector = [(name, float(baseline[name])) for name in PARAM_NAMES]
    return baseline_vector, bounds


def format_vector(vector: dict[str, float]) -> str:
    return " ".join(f"{vector[name]:.6g}" for name in PARAM_NAMES)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print the V10/V14 mesh-ranking test plan without executing it."
    )
    parser.add_argument(
        "--aoa-deg",
        required=True,
        type=float,
        help="Single AoA in degrees to include in the plan.",
    )
    args = parser.parse_args()
    if not math.isfinite(args.aoa_deg):
        parser.error("--aoa-deg must be finite")
    aoa_deg = args.aoa_deg

    baseline_items, bounds = load_planning_bounds()
    baseline = dict(baseline_items)
    thinnest = dict(baseline)
    thinnest["root_tc"] = bounds["root_tc"][0]
    thinnest["tip_tc"] = bounds["tip_tc"][0]

    print("MESH-RANKING TEST PLAN (print-only; no commands are executed)")
    print(f"Requested AoA: {aoa_deg:.1f} deg")
    print(
        "Campaign LF: 4.0 deg, 20.0 m/s, objective L/D=Cl/Cd "
        "[lf_evaluator.py:84, lf_evaluator.py:121, lf_evaluator.py:125]"
    )
    print(
        "Campaign HF: 4.0 deg, 20.0 m/s, objective L/D=Cl/Cd "
        "[multi_fidelity_campaign.py:135, multi_fidelity_campaign.py:781, "
        "modules/openfoam_runner/runner.py:616]"
    )
    print("Baseline design:")
    print("  " + " ".join(f"{name}={baseline[name]:.6g}" for name in PARAM_NAMES))
    print("Thinnest-section design:")
    print("  " + " ".join(f"{name}={thinnest[name]:.6g}" for name in PARAM_NAMES))
    print()

    for design_name, vector in (
        ("baseline", baseline),
        ("thinnest-section", thinnest),
    ):
        print(f"=== {design_name} ===")
        print("1. Generate wing geometry and mesh:")
        for variant in VARIANTS:
            mesh_command = (
                f"python scripts/mesh_layer_sweep.py "
                f"--design-vector {format_vector(vector)} "
                f"--variants {variant} "
                f"--output-dir <plan-output>/{design_name}/{variant}"
            )
            print(f"  {mesh_command}")

        print("2. Generate and solve the requested AoA case from each downloaded mesh:")
        for variant in VARIANTS:
            aoa_tag = f"{aoa_deg:.1f}"
            print(
                f"  AoA {aoa_tag}: "
                f"python scripts/solve_mesh_case.py "
                f"<plan-output>/{design_name}/{variant}/<downloaded-mesh-case> "
                f"--case-dir <plan-output>/{design_name}/{variant}/case_aoa_{aoa_tag} "
                f"--aoa-deg {aoa_tag} "
                f"--dry-run"
            )
            print("  Expected outputs: Cl, Cd, L/D = Cl/Cd")
        print()

    print("Notes:")
    print("- Each mesh command is independent of AoA.")
    print("- The solve plan requires the existing mesh first.")
    print(f"- Exactly one requested AoA is planned: {aoa_deg:.1f} deg.")
    print("- The solve helper may need an AoA argument to match this plan; this")
    print("  print-only script does not change or execute either mesh or solve settings.")
    print("- No mesh, geometry, upload, SLURM, or solve action is performed by this script.")


if __name__ == "__main__":
    main()
