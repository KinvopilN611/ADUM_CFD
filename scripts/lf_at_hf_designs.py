from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from scipy.stats import qmc, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "modules") not in sys.path:
    sys.path.insert(0, str(ROOT / "modules"))

from binary_paths import BinaryResolutionError, resolve_avl_path, resolve_xfoil_path
from lf_evaluator import LowFidelityEvaluator, XFoilConfig
from modules.avl_integration.avl_runner import AVLRunner
from multi_fidelity_campaign import (
    AVL_PATH,
    DEFAULT_HF_INIT_SEED,
    TARGET_WING_AREA,
    XFOIL_CONFIG,
    build_wing_from_vector,
    get_conservative_bounds,
)


PARAM_NAMES = [
    "semi_span",
    "taper_ratio",
    "twist_tip",
    "sweep_LE",
    "root_tc",
    "root_max_camber",
    "root_camber_pos",
    "tip_tc",
    "tip_max_camber",
]
DEFAULT_FIXED_PROFILE = np.array([0.12, 0.02, 0.30, 0.10, 0.01], dtype=float)


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate LF L/D against campaign HF diagnostics or a Sobol sample."
    )
    parser.add_argument(
        "--sobol",
        type=int,
        default=None,
        metavar="N",
        help="Evaluate N Sobol points in P1-P4 and write results/lf_sobol_N.csv.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        metavar="PATH",
        help="Read P1-P4 and Actual_HF from an input CSV.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.sobol is not None and args.sobol <= 0:
        parser.error("--sobol N must be a positive integer")
    if args.sobol is not None and args.csv is not None:
        parser.error("--sobol and --csv are mutually exclusive")
    return args


def get_sobol_4d_bounds() -> tuple[np.ndarray, np.ndarray]:
    """Return P1-P4 campaign bounds and fixed P5-P9 profile values."""
    try:
        from modules.baseline_loader import load_baseline_config

        baseline_path = ROOT / "config" / "baseline.yaml"
        baseline_config = load_baseline_config(
            baseline_path,
            param_names=PARAM_NAMES,
        )
        param_bounds = np.asarray(baseline_config.compute_bounds(), dtype=float)
        fixed_profile = np.asarray(
            baseline_config.get_baseline_vector()[4:9],
            dtype=float,
        )
    except (FileNotFoundError, ImportError, ValueError):
        param_bounds = np.asarray(get_conservative_bounds(9), dtype=float)
        fixed_profile = DEFAULT_FIXED_PROFILE.copy()
    return param_bounds[:4].copy(), fixed_profile


def evaluate_sobol(
    n_points: int,
    lf_evaluator: LowFidelityEvaluator,
) -> tuple[list[dict[str, object]], Path]:
    bounds_4d, fixed_profile = get_sobol_4d_bounds()
    sampler = qmc.Sobol(d=4, scramble=True, seed=DEFAULT_HF_INIT_SEED)
    unit_points = sampler.random(n=n_points)
    points_4d = (
        bounds_4d[:, 0]
        + unit_points * (bounds_4d[:, 1] - bounds_4d[:, 0])
    )

    rows: list[dict[str, object]] = []
    for point_4d in points_4d:
        design = np.concatenate([point_4d, fixed_profile])
        wing = build_wing_from_vector(design, target_area=TARGET_WING_AREA)
        lf_result = lf_evaluator.evaluate(wing, v_inf=20.0)
        if lf_result is None:
            lf_ld = lf_cl = lf_cd = None
        else:
            lf_ld = lf_result.CL_CD
            lf_cl = lf_result.CL
            lf_cd = lf_result.CD
        rows.append(
            {
                "P1": float(point_4d[0]),
                "P2": float(point_4d[1]),
                "P3": float(point_4d[2]),
                "P4": float(point_4d[3]),
                "LF_LD": lf_ld,
                "CL": lf_cl,
                "CD": lf_cd,
            }
        )

    output_path = ROOT / "results" / f"lf_sobol_{n_points}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["P1", "P2", "P3", "P4", "LF_LD", "CL", "CD"]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: "" if value is None else value
                    for key, value in row.items()
                }
            )
    return rows, output_path


def evaluate_csv(
    csv_path: Path,
    lf_evaluator: LowFidelityEvaluator,
) -> tuple[list[dict[str, object]], float | None, float | None, Path]:
    bounds_4d, fixed_profile = get_sobol_4d_bounds()
    del bounds_4d

    rows: list[dict[str, object]] = []
    lf_hf_pairs: list[tuple[float, float]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = [*(f"P{i}" for i in range(1, 5)), "Actual_HF"]
        missing_columns = [name for name in required if name not in (reader.fieldnames or [])]
        if missing_columns:
            raise ValueError(
                "missing required CSV columns: " + ", ".join(missing_columns)
            )

        for row in reader:
            try:
                point_4d = np.array(
                    [float(row[f"P{i}"]) for i in range(1, 5)],
                    dtype=float,
                )
                actual_hf = float(row["Actual_HF"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid CSV row: {exc}") from exc

            design = np.concatenate([point_4d, fixed_profile])
            wing = build_wing_from_vector(design, target_area=TARGET_WING_AREA)
            lf_result = lf_evaluator.evaluate(wing, v_inf=20.0)
            if lf_result is None:
                lf_ld = lf_cl = lf_cd = None
            else:
                lf_ld = lf_result.CL_CD
                lf_cl = lf_result.CL
                lf_cd = lf_result.CD
                if np.isfinite(lf_ld) and np.isfinite(actual_hf):
                    lf_hf_pairs.append((float(lf_ld), float(actual_hf)))

            rows.append(
                {
                    "P1": float(point_4d[0]),
                    "P2": float(point_4d[1]),
                    "P3": float(point_4d[2]),
                    "P4": float(point_4d[3]),
                    "LF_LD": lf_ld,
                    "CL": lf_cl,
                    "CD": lf_cd,
                    "Actual_HF": actual_hf,
                }
            )

    rho: float | None = None
    p_value: float | None = None
    if len(lf_hf_pairs) >= 2:
        correlation = spearmanr(
            [lf for lf, _ in lf_hf_pairs],
            [hf for _, hf in lf_hf_pairs],
        )
        rho_candidate = float(correlation.statistic)
        p_candidate = float(correlation.pvalue)
        rho = rho_candidate if np.isfinite(rho_candidate) else None
        p_value = p_candidate if np.isfinite(p_candidate) else None

    output_path = csv_path.with_name(f"{csv_path.stem}_lf.csv")
    fieldnames = [
        "P1",
        "P2",
        "P3",
        "P4",
        "LF_LD",
        "CL",
        "CD",
        "Actual_HF",
        "Spearman_rho",
        "Spearman_p",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{
                        key: "" if value is None else value
                        for key, value in row.items()
                    },
                    "Spearman_rho": "" if rho is None else rho,
                    "Spearman_p": "" if p_value is None else p_value,
                }
            )
    return rows, rho, p_value, output_path


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    csv_path = (
        args.csv
        if args.csv is not None
        else ROOT / "results" / "campaign_results" / "bo_diagnostics.csv"
    )
    if args.sobol is None and not csv_path.exists():
        print(f"ERROR: diagnostics CSV not found: {csv_path}")
        return 2

    missing = []
    try:
        avl_path = Path(resolve_avl_path(str(AVL_PATH)))
    except BinaryResolutionError as exc:
        missing.append(str(exc))
    try:
        xfoil_path = Path(resolve_xfoil_path(str(XFOIL_CONFIG["binary_path"])))
    except BinaryResolutionError as exc:
        missing.append(str(exc))
    if missing:
        print("ERROR: required binary/binaries missing:")
        for item in missing:
            print(f"  {item}")
        return 2

    temp_dir = Path(tempfile.mkdtemp(prefix="lf_at_hf_designs_"))
    lf_failed = False
    avl_runner = AVLRunner(avl_path=str(avl_path), work_dir=str(temp_dir / "avl"))
    try:
        xfoil_config = XFoilConfig(
            binary_path=str(xfoil_path),
            reynolds=500000.0,
            objective_aoa_deg=4.0,
        )
        lf_evaluator = LowFidelityEvaluator(avl_runner, xfoil_config)

        if args.sobol is not None:
            rows, output_path = evaluate_sobol(args.sobol, lf_evaluator)
            print("P1 P2 P3 P4 LF_LD CL CD")
            for row in rows:
                print(
                    " ".join(
                        [
                            *(f"{row[f'P{i}']:.6g}" for i in range(1, 5)),
                            "None" if row["LF_LD"] is None else f"{row['LF_LD']:.6g}",
                            "None" if row["CL"] is None else f"{row['CL']:.6g}",
                            "None" if row["CD"] is None else f"{row['CD']:.6g}",
                        ]
                    )
                )
            print(f"Wrote {len(rows)} rows to {output_path}")
            return 0

        if args.csv is not None:
            try:
                rows, rho, p_value, output_path = evaluate_csv(
                    csv_path,
                    lf_evaluator,
                )
            except ValueError as exc:
                print(f"ERROR: invalid CSV: {exc}")
                return 2

            print("P1 P2 P3 P4 LF_LD CL CD Actual_HF")
            for row in rows:
                lf_failed = lf_failed or row["LF_LD"] is None
                print(
                    " ".join(
                        [
                            *(f"{row[f'P{i}']:.6g}" for i in range(1, 5)),
                            "None" if row["LF_LD"] is None else f"{row['LF_LD']:.6g}",
                            "None" if row["CL"] is None else f"{row['CL']:.6g}",
                            "None" if row["CD"] is None else f"{row['CD']:.6g}",
                            "None" if row["Actual_HF"] is None else f"{row['Actual_HF']:.6g}",
                        ]
                    )
                )
            rho_text = "None" if rho is None else f"{rho:.6g}"
            p_text = "None" if p_value is None else f"{p_value:.6g}"
            print(f"Spearman rho={rho_text} p={p_text}")
            print(f"Wrote {len(rows)} rows to {output_path}")
            return 0

        print(
            "P1 P2 P3 P4 LF_LD LF_CL LF_CD HF_Actual_HF"
        )
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                try:
                    design = np.array(
                        [float(row[f"P{i}"]) for i in range(1, 10)],
                        dtype=float,
                    )
                    hf_actual = float(row["Actual_HF"])
                except (KeyError, TypeError, ValueError) as exc:
                    print(f"ERROR: invalid diagnostics row: {exc}")
                    continue

                wing = build_wing_from_vector(
                    design,
                    target_area=TARGET_WING_AREA,
                )
                lf_result = lf_evaluator.evaluate(wing, v_inf=20.0)
                if lf_result is None:
                    lf_failed = True
                    print(
                        " ".join(
                            [
                                *(f"{value:.6g}" for value in design[:4]),
                                "None",
                                "None",
                                "None",
                                f"{hf_actual:.6g}",
                            ]
                        )
                    )
                    continue

                print(
                    " ".join(
                        [
                            *(f"{value:.6g}" for value in design[:4]),
                            f"{lf_result.CL_CD:.6g}",
                            f"{lf_result.CL:.6g}",
                            f"{lf_result.CD:.6g}",
                            f"{hf_actual:.6g}",
                        ]
                    )
                )
    finally:
        if lf_failed:
            print(f"ERROR: preserved LF work directory: {temp_dir}")
        else:
            shutil.rmtree(temp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
