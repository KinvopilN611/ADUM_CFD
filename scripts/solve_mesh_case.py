"""Generate and solve a production-settings OpenFOAM case from a downloaded mesh."""

from __future__ import annotations

import argparse
import math
import os
import posixpath
import re
import shlex
import statistics
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.openfoam_runner.case_generator import CaseGenerator
from modules.openfoam_runner.cluster_runner import ClusterConfig, ClusterRunner
from modules.openfoam_runner.parse_mesh_summary import read_patch_scalar_field
from scripts.first_layer_stats import (
    _bin_indices,
    _face_geometry,
    _iter_face_rows,
    _patch_range,
    _read_numeric_list,
)

VELOCITY_MPS = 20.0
AOA_DEG = 0.0
DENSITY_KG_M3 = 1.225
KINEMATIC_VISCOSITY_M2_S = 1.5e-5
REFERENCE_AREA_M2 = 0.3
REFERENCE_LENGTH_M = 0.4
SOLVER_END_TIME = 1000
N_CORES = 16

_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_YPLUS_STATS = re.compile(
    rf"min(?:imum)?\s*[=:]\s*({_FLOAT}).*?"
    rf"max(?:imum)?\s*[=:]\s*({_FLOAT}).*?"
    rf"(?:average|avg|mean)\s*[=:]\s*({_FLOAT})",
    re.IGNORECASE,
)
_SOLVER_MODULE = re.compile(r"(?m)^\s*solver\s+([A-Za-z0-9_.+-]+)\s*;")
_OF_CMD = re.compile(r"(?m)^\s*OF_CMD=(.+)$")
_SINGULARITY_IMAGE = re.compile(r"\bsingularity\s+exec\s+(['\"]?)([^\s'\"]+)\1")
_RESIDUAL_LINE = re.compile(
    rf"Solving\s+for\s+(\S+),\s*Initial residual\s*=\s*({_FLOAT}),\s*"
    rf"Final residual\s*=\s*({_FLOAT})",
    re.IGNORECASE,
)
_TIME_VALUE = re.compile(r"^[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?$")
_YPLUS_THRESHOLDS = (1.5, 5.0, 30.0)


def validate_mesh_case(mesh_case_dir: Path) -> Path:
    """Return the mesh path after checking the required wing patch is present."""
    poly_mesh = mesh_case_dir / "constant" / "polyMesh"
    if not poly_mesh.is_dir():
        raise FileNotFoundError(f"Mesh directory not found: {poly_mesh}")

    boundary_file = poly_mesh / "boundary"
    if not boundary_file.is_file():
        raise FileNotFoundError(f"Mesh boundary file not found: {boundary_file}")
    if "wing_surface" not in boundary_file.read_text(encoding="utf-8", errors="replace"):
        raise ValueError(f"Mesh does not define the required wing_surface patch: {boundary_file}")
    return poly_mesh


def generate_solver_case(
    mesh_case_dir: Path,
    case_dir: Path,
    aoa_deg: float = AOA_DEG,
) -> Path:
    """Generate the production-default solver case while preserving the downloaded mesh."""
    mesh_case_dir = mesh_case_dir.resolve()
    case_dir = case_dir.resolve()
    validate_mesh_case(mesh_case_dir)
    if case_dir == mesh_case_dir:
        raise ValueError("The solver case directory must differ from the downloaded mesh directory.")
    if case_dir.exists():
        raise FileExistsError(f"Solver case directory already exists: {case_dir}")

    generator = CaseGenerator(str(mesh_case_dir), str(case_dir))
    generator.generate_case(
        aoa=aoa_deg,
        velocity_mag=VELOCITY_MPS,
        rho=DENSITY_KG_M3,
        nu=KINEMATIC_VISCOSITY_M2_S,
        solver_settings={"end_time": SOLVER_END_TIME},
        ref_area=REFERENCE_AREA_M2,
        ref_length=REFERENCE_LENGTH_M,
        n_cores=N_CORES,
    )

    system_dir = case_dir / "system"
    for name, template in (
        ("fvSchemes", CaseGenerator.FV_SCHEMES_TEMPLATE),
        ("fvSolution", CaseGenerator.FV_SOLUTION_TEMPLATE),
    ):
        target = system_dir / name
        if not target.is_file():
            target.write_text(template, encoding="utf-8", newline="\n")

    decompose_dict = CaseGenerator.DECOMPOSE_PAR_DICT_TEMPLATE.format(n_cores=N_CORES)
    (system_dir / "decomposeParDict").write_text(
        decompose_dict, encoding="utf-8", newline="\n"
    )
    return case_dir


def _read_solver_module(control_dict: Path) -> str:
    if not control_dict.is_file():
        raise FileNotFoundError(f"OpenFOAM controlDict not found: {control_dict}")
    control_text = control_dict.read_text(encoding="utf-8", errors="replace")
    control_text = re.sub(r"/\*.*?\*/|//[^\r\n]*", "", control_text, flags=re.DOTALL)
    module_match = _SOLVER_MODULE.search(control_text)
    if not module_match:
        raise ValueError(f"No solver module entry found in {control_dict}")
    return module_match.group(1)


def add_timing_and_yplus_postprocess(
    solve_script: Path, cluster_config: ClusterConfig
) -> None:
    """Time the solve, then run foamPostProcess yPlus using the case solver module."""
    lines = solve_script.read_text(encoding="utf-8").splitlines()
    control_dict = solve_script.parent / "system" / "controlDict"
    solver_module = _read_solver_module(control_dict)

    solver_lines = [
        index
        for index, line in enumerate(lines)
        if line.lstrip().startswith("mpirun ")
        and "-parallel" in line
        and "tee log." in line
    ]
    if len(solver_lines) != 1:
        raise RuntimeError(
            "Expected one parallel solver command in the generated solve.slurm."
        )

    solver_index = solver_lines[0]
    lines[solver_index : solver_index + 1] = [
        "solve_start=$(date +%s.%N)",
        lines[solver_index],
        "solve_end=$(date +%s.%N)",
        (
            "awk -v start=\"$solve_start\" -v end=\"$solve_end\" "
            "'BEGIN { printf \"%.3f\\n\", end - start }' "
            "> solve_wall_time_seconds.txt"
        ),
    ]
    lines.extend(
        ["", *_yplus_postprocess_lines(solver_module, cluster_config.container_path), ""]
    )
    solve_script.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _yplus_postprocess_lines(
    solver_module: str, container_path: str | None
) -> list[str]:
    warning = (
        "    echo 'WARNING: yPlus post-processing failed; "
        "continuing with force results.'"
    )
    if container_path:
        inner_command = (
            "$OF_CMD && { set +e; set -o pipefail; "
            f"foamPostProcess -solver {solver_module} -func yPlus -latestTime "
            "2>&1 | tee log.yPlus; yplus_status=\\$?; "
            "foamListTimes -latestTime > yplus_latest_time.txt; "
            "time_status=\\$?; set -e; "
            "[ \\$yplus_status -eq 0 ] && [ \\$time_status -eq 0 ]; }"
        )
        command = (
            "srun -n 1 singularity exec "
            f'{shlex.quote(container_path)} bash -lc "{inner_command}"'
        )
        return [f"if ! {command}; then", warning, "fi"]

    return [
        "if ! {",
        "    set +e",
        "    set -o pipefail",
        f"    foamPostProcess -solver {solver_module} -func yPlus -latestTime "
        "2>&1 | tee log.yPlus",
        "    yplus_status=$?",
        "    foamListTimes -latestTime > yplus_latest_time.txt",
        "    time_status=$?",
        "    set -e",
        '    [ "$yplus_status" -eq 0 ] && [ "$time_status" -eq 0 ]',
        "}; then",
        warning,
        "fi",
    ]


def parse_wing_surface_yplus(log_text: str) -> tuple[float, float, float]:
    """Extract min, max, and average yPlus from the OpenFOAM function output."""
    lines = log_text.splitlines()
    for index, line in enumerate(lines):
        if "wing_surface" not in line:
            continue
        context = " ".join(lines[index : index + 4])
        match = _YPLUS_STATS.search(context)
        if match:
            return (
                float(match.group(1)),
                float(match.group(2)),
                float(match.group(3)),
            )
    raise ValueError("No yPlus min/max/average statistics found for wing_surface.")


def _wing_surface_face_data(case_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return wing_surface face areas and normalized chordwise x coordinates."""
    mesh_dir = case_dir / "constant" / "polyMesh"
    if not mesh_dir.is_dir():
        raise FileNotFoundError(f"constant/polyMesh not found in {case_dir}")
    points = _read_numeric_list(mesh_dir, "points", components=3)
    face_start, face_count = _patch_range(mesh_dir, "wing_surface")
    areas = np.full(face_count, np.nan, dtype=np.float64)
    chordwise_xc = np.empty(face_count, dtype=np.float64)
    reference = np.mean(points, axis=0)

    face_rows: list[list[int]] = []
    face_ids: list[int] = []

    def process_batch() -> None:
        if not face_rows:
            return
        lengths = np.asarray([len(row) for row in face_rows], dtype=np.int64)
        for length in np.unique(lengths):
            positions = np.flatnonzero(lengths == length)
            vertex_ids = np.asarray([face_rows[index] for index in positions], dtype=np.int64)
            area_vectors, centers, _, _ = _face_geometry(points[vertex_ids], reference)
            local_ids = np.asarray([face_ids[index] for index in positions]) - face_start
            vertices = points[vertex_ids]
            face_areas = np.zeros(len(positions), dtype=np.float64)
            for vertex_index in range(1, vertices.shape[1] - 1):
                cross = np.cross(
                    vertices[:, vertex_index, :] - vertices[:, 0, :],
                    vertices[:, vertex_index + 1, :] - vertices[:, 0, :],
                )
                face_areas += np.linalg.norm(cross, axis=1) * 0.5
            areas[local_ids] = face_areas
            chordwise_xc[local_ids] = centers[:, 0]
        face_rows.clear()
        face_ids.clear()

    for face_id, row in _iter_face_rows(mesh_dir):
        if face_start <= face_id < face_start + face_count:
            face_ids.append(face_id)
            face_rows.append(row)
            if len(face_rows) >= 30000:
                process_batch()
    process_batch()
    if face_count == 0 or np.any(~np.isfinite(areas)) or np.any(areas <= 0):
        raise ValueError("wing_surface has missing or invalid face areas")

    x_min, x_max = float(np.min(chordwise_xc)), float(np.max(chordwise_xc))
    if math.isclose(x_min, x_max):
        chordwise_xc.fill(0.0)
    else:
        chordwise_xc = (chordwise_xc - x_min) / (x_max - x_min)
    return areas, chordwise_xc


def _weighted_yplus_stats(values: np.ndarray, areas: np.ndarray) -> dict[str, Any]:
    if values.size == 0 or values.size != areas.size:
        raise ValueError("yPlus values and wing_surface face areas must have equal non-zero lengths")
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("wing_surface yPlus values must be finite and non-negative")
    if np.any(~np.isfinite(areas)) or np.any(areas <= 0):
        raise ValueError("wing_surface face areas must be finite and positive")
    area_total = float(np.sum(areas))
    return {
        "count": int(values.size),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
        "p99": float(np.percentile(values, 99)),
        "area_fraction_below": {
            threshold: float(np.sum(areas[values < threshold]) / area_total)
            for threshold in _YPLUS_THRESHOLDS
        },
    }


def analyze_wing_surface_yplus(case_dir: Path, yplus_path: Path) -> dict[str, Any]:
    """Compute yPlus statistics and area-weighted fractions from the patch field."""
    face_start, face_count = _patch_range(case_dir / "constant" / "polyMesh", "wing_surface")
    values = read_patch_scalar_field(yplus_path, "wing_surface", face_count)
    if values is None:
        raise ValueError(f"Could not read wing_surface yPlus values from {yplus_path}")
    yplus = np.asarray(values, dtype=np.float64)
    areas, chordwise_xc = _wing_surface_face_data(case_dir)
    if yplus.size != face_count or areas.size != face_count:
        raise ValueError(
            f"wing_surface yPlus/mesh face count mismatch: field={yplus.size}, "
            f"areas={areas.size}, patch={face_count}"
        )

    bins = _bin_indices(chordwise_xc)
    return {
        "overall": _weighted_yplus_stats(yplus, areas),
        "chordwise": [
            {
                "bin": index,
                "range": (index / 10, (index + 1) / 10),
                **(
                    _weighted_yplus_stats(yplus[bins == index], areas[bins == index])
                    if np.any(bins == index)
                    else {"count": 0}
                ),
            }
            for index in range(10)
        ],
    }


def _mesh_cell_count(case_dir: Path) -> int:
    mesh_dir = case_dir / "constant" / "polyMesh"
    owner = _read_numeric_list(mesh_dir, "owner")
    neighbour = _read_numeric_list(mesh_dir, "neighbour")
    if owner.size == 0:
        raise ValueError(f"polyMesh owner list is empty: {mesh_dir}")
    return int(max(owner.max(initial=0), neighbour.max(initial=0))) + 1


def parse_final_residuals(log_text: str) -> dict[str, float]:
    """Return the last reported final linear-solver residual for each field."""
    residuals = {
        match.group(1): float(match.group(3))
        for match in _RESIDUAL_LINE.finditer(log_text)
    }
    if not residuals:
        raise ValueError("No final residuals found in solver log.")
    return residuals


def parse_force_coeff_history(path: Path) -> dict[str, dict[str, float | int | None]]:
    """Parse Cd/Cl history and summarize the last value and final 100 samples."""
    if not path.is_file():
        raise FileNotFoundError(f"Force-coefficient history not found: {path}")
    header = None
    records: list[tuple[float, float]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            columns = stripped.lstrip("#").split()
            normalized = {name.lower(): index for index, name in enumerate(columns)}
            if "cd" in normalized and "cl" in normalized:
                header = normalized
            continue
        if header is None:
            continue
        tokens = stripped.split()
        if len(tokens) <= max(header["cd"], header["cl"]):
            raise ValueError(f"Malformed force-coefficient row in {path}: {line}")
        try:
            cd, cl = float(tokens[header["cd"]]), float(tokens[header["cl"]])
        except ValueError as exc:
            raise ValueError(f"Malformed force-coefficient row in {path}: {line}") from exc
        if not math.isfinite(cd) or not math.isfinite(cl):
            raise ValueError(f"Non-finite force coefficient in {path}: {line}")
        records.append((cd, cl))
    if header is None or not records:
        raise ValueError(f"No Cd/Cl history found in {path}")

    summaries = {}
    for name, column in (("Cd", 0), ("Cl", 1)):
        values = [record[column] for record in records]
        window = values[-100:]
        first, last = window[0], window[-1]
        summaries[name] = {
            "last": last,
            "mean_last": statistics.fmean(window),
            "min_last": min(window),
            "max_last": max(window),
            "std_last": statistics.pstdev(window),
            "window_count": len(window),
            "relative_change": (
                (last - first) / abs(first) if not math.isclose(first, 0.0) else None
            ),
        }
    return summaries


def _read_latest_time(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Latest yPlus time marker not found: {path}")
    time_value = path.read_text(encoding="utf-8").strip()
    if not _TIME_VALUE.fullmatch(time_value):
        raise ValueError(f"Invalid latest time in {path}: {time_value!r}")
    return time_value


def _print_table(rows: list[tuple[str, str]], title: str) -> None:
    print(title)
    print("Metric | Value")
    for metric, value in rows:
        print(f"{metric} | {value}")


def print_solver_summary(
    cells: int,
    solve_time: float,
    residuals: dict[str, float],
    coefficients: dict[str, dict[str, float | int | None]],
    yplus: dict[str, Any] | None,
) -> None:
    rows = [
        ("Cells", f"{cells:,}"),
        ("Solve time (s)", f"{solve_time:.3f}"),
    ]
    rows.extend(
        (f"Final residual {field}", f"{value:.6g}")
        for field, value in sorted(residuals.items())
    )
    for name in ("Cd", "Cl"):
        coefficient = coefficients[name]
        count = int(coefficient["window_count"])
        change = coefficient["relative_change"]
        rows.extend(
            (
                (f"{name} last", f"{coefficient['last']:.8g}"),
                (f"{name} mean (last {count})", f"{coefficient['mean_last']:.8g}"),
                (f"{name} min (last {count})", f"{coefficient['min_last']:.8g}"),
                (f"{name} max (last {count})", f"{coefficient['max_last']:.8g}"),
                (f"{name} std (last {count})", f"{coefficient['std_last']:.8g}"),
                (
                    f"{name} relative change (last {count})",
                    "undefined (zero baseline)" if change is None else f"{change:+.3%}",
                ),
            )
        )
    if yplus is not None:
        overall = yplus["overall"]
        rows.extend(
            (
                ("y+ min", f"{overall['minimum']:.6g}"),
                ("y+ max", f"{overall['maximum']:.6g}"),
                ("y+ mean", f"{overall['mean']:.6g}"),
                ("y+ median", f"{overall['median']:.6g}"),
            )
        )
    _print_table(rows, "Solver summary")
    print(
        "Coefficient window: last up to 100 data rows; signed relative change="
        "(last-first)/abs(first)."
    )


def print_force_coefficient_summary(
    coefficients: dict[str, dict[str, float | int | None]],
) -> None:
    rows = []
    for name in ("Cd", "Cl"):
        coefficient = coefficients[name]
        count = int(coefficient["window_count"])
        rows.extend(
            (
                (f"{name} final", f"{coefficient['last']:.8g}"),
                (f"{name} mean (last {count})", f"{coefficient['mean_last']:.8g}"),
                (f"{name} min (last {count})", f"{coefficient['min_last']:.8g}"),
                (f"{name} max (last {count})", f"{coefficient['max_last']:.8g}"),
                (f"{name} std (last {count})", f"{coefficient['std_last']:.8g}"),
            )
        )
    _print_table(rows, "Force coefficient summary")


def print_yplus_distribution(yplus: dict[str, Any]) -> None:
    headers = (
        "Region", "Faces", "Median", "P90", "P99",
        "<1.5 area", "<5 area", "<30 area",
    )
    print("wing_surface yPlus distribution (fractions area-weighted)")
    print(" | ".join(headers))
    regions = [("overall", yplus["overall"])]
    regions.extend(
        (f"x/c {item['range'][0]:.1f}-{item['range'][1]:.1f}", item)
        for item in yplus["chordwise"]
    )
    for region, stats in regions:
        fractions = stats.get("area_fraction_below", {})
        print(" | ".join((
            region,
            str(stats["count"]),
            *(
                "NA" if key not in stats else f"{stats[key]:.6g}"
                for key in ("median", "p90", "p99")
            ),
            *(
                "NA" if threshold not in fractions else f"{fractions[threshold]:.3%}"
                for threshold in _YPLUS_THRESHOLDS
            ),
        )))


def _new_run_id() -> str:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    return f"{timestamp}_{uuid.uuid4().hex[:8]}"


def _default_case_dir(mesh_case_dir: Path) -> Path:
    case_dir = mesh_case_dir.parent / f"{mesh_case_dir.name}_solve"
    while case_dir.exists():
        case_dir = mesh_case_dir.parent / f"{mesh_case_dir.name}_solve_{_new_run_id()}"
    return case_dir


def _parse_node_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise argparse.ArgumentTypeError(
            "Node must be a single SLURM node name using letters, numbers, '.', '_' or '-'."
        )
    return value


def _print_dry_run(
    mesh_case_dir: Path, case_dir: Path, config: ClusterConfig, aoa_deg: float = AOA_DEG
) -> None:
    remote_case_dir = posixpath.join(
        config.remote_base_dir, "mesh_case_solves", "<generated-run-id>"
    )
    print("DRY RUN — no files written and no cluster connection made.")
    print(f"Mesh input: {mesh_case_dir / 'constant' / 'polyMesh'}")
    print(f"Generated solver case: {case_dir}")
    print(f"Remote case directory: {remote_case_dir}")
    print(f"SLURM node: {config.node_list or 'any available node'}")
    print(
        f"Solver settings: foamRun/incompressibleFluid, AoA={aoa_deg:g} deg, "
        f"U={VELOCITY_MPS:g} m/s, endTime={SOLVER_END_TIME}, ranks={N_CORES}"
    )
    print(
        f"Physics: kOmegaSST, rho={DENSITY_KG_M3:g} kg/m^3, "
        f"nu={KINEMATIC_VISCOSITY_M2_S:g} m^2/s"
    )
    print(
        f"References: area={REFERENCE_AREA_M2:g} m^2, "
        f"length={REFERENCE_LENGTH_M:g} m"
    )
    print(
        "Solver numerics: retain mesh-case fvSchemes/fvSolution; "
        "fill defaults when absent."
    )
    print(f"SLURM resources: {config.n_cores} tasks, {config.max_wall_time_solve} wall time")
    print(
        "Submitted workflow: decomposePar -force; foamRun -parallel; "
        "reconstructPar -latestTime; foamPostProcess -solver incompressibleFluid "
        "-func yPlus -latestTime"
    )
    print(
        "Upload includes constant/polyMesh; the solve wall time and latest yPlus field "
        "are captured for local diagnostics."
    )


def _download_solver_outputs(
    runner: ClusterRunner,
    remote_case_dir: str,
    case_dir: Path,
    include_solve_wall_time: bool = False,
    include_yplus_job_logs: bool = False,
) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    required = [
        ("log.solve", "log.solve"),
        ("postProcessing", "postProcessing"),
    ]
    if include_solve_wall_time:
        required.append(("solve_wall_time_seconds.txt", "solve_wall_time_seconds.txt"))
    for remote_name, local_name in required:
        remote_path = posixpath.join(remote_case_dir, remote_name)
        if not runner.download_dir(remote_path, str(case_dir / local_name)):
            raise RuntimeError(f"Could not download solve result: {remote_name}")

    optional_names = ["log.yPlus"]
    if include_yplus_job_logs:
        optional_names.extend(("log_yplus.out", "log_yplus.err"))
    for remote_name in optional_names:
        remote_path = posixpath.join(remote_case_dir, remote_name)
        if not runner.download_dir(remote_path, str(case_dir / remote_name)):
            print(f"WARNING: Could not download optional yPlus result: {remote_name}")


def _download_latest_yplus(
    runner: ClusterRunner, remote_case_dir: str, case_dir: Path
) -> Path | None:
    marker = case_dir / "yplus_latest_time.txt"
    remote_marker = posixpath.join(remote_case_dir, "yplus_latest_time.txt")
    if not runner.download_dir(remote_marker, str(marker)):
        print("WARNING: Could not download latest yPlus time marker.")
        return None
    try:
        latest_time = _read_latest_time(marker)
    except (OSError, ValueError) as exc:
        print(f"WARNING: Could not determine latest yPlus time: {exc}")
        return None

    remote_name = posixpath.join(remote_case_dir, latest_time, "yPlus")
    local_path = case_dir / latest_time / "yPlus"
    if not runner.download_dir(remote_name, str(local_path)):
        print(f"WARNING: Could not download latest yPlus field: {latest_time}/yPlus")
        return None
    return local_path


def _analyze_downloaded_yplus(case_dir: Path, yplus_path: Path | None) -> dict[str, Any] | None:
    if yplus_path is None:
        return None
    if not (case_dir / "constant" / "polyMesh").is_dir():
        print("WARNING: yPlus field downloaded, but local polyMesh is unavailable for analysis.")
        return None
    try:
        return analyze_wing_surface_yplus(case_dir, yplus_path)
    except (OSError, ValueError, KeyError) as exc:
        print(f"WARNING: Could not analyze yPlus field: {exc}")
        return None


def _force_coeff_path(case_dir: Path) -> Path:
    output_dir = case_dir / "postProcessing" / "forceCoeffs" / "0"
    for filename in ("coefficient.dat", "forceCoeffs.dat"):
        path = output_dir / filename
        if path.is_file():
            return path
    raise FileNotFoundError(f"No forceCoeffs data file found in {output_dir}")


def _build_yplus_only_slurm(solve_script: Path, solver_module: str) -> str:
    solve_lines = solve_script.read_text(encoding="utf-8", errors="replace").splitlines()
    solve_text = "\n".join(solve_lines)
    of_cmd_matches = list(_OF_CMD.finditer(solve_text))
    if len(of_cmd_matches) != 1:
        raise ValueError(f"Expected one OF_CMD assignment in {solve_script}")
    image_match = _SINGULARITY_IMAGE.search(solve_text)
    if image_match is None:
        raise ValueError(f"No Singularity image found in {solve_script}")

    shebang = next((line for line in solve_lines if line.startswith("#!")), "#!/bin/bash")
    directives = []
    seen = set()
    replacements = {
        "--job-name=": "#SBATCH --job-name=yplus_only",
        "--output=": "#SBATCH --output=log_yplus.out",
        "--error=": "#SBATCH --error=log_yplus.err",
        "--ntasks-per-node=": "#SBATCH --ntasks-per-node=1",
        "--ntasks=": "#SBATCH --ntasks=1",
    }
    for line in solve_lines:
        if not line.startswith("#SBATCH "):
            continue
        replacement = next(
            (value for prefix, value in replacements.items() if prefix in line), line
        )
        directives.append(replacement)
        for prefix in replacements:
            if prefix in line:
                seen.add(prefix)
    for prefix, replacement in replacements.items():
        if prefix not in seen:
            directives.append(replacement)

    modules = [line for line in solve_lines if line.startswith("module ")]
    ompi_exports = [
        line for line in solve_lines if line.startswith("export OMPI_MCA_")
    ]
    of_cmd_line = solve_lines[
        next(
            index
            for index, line in enumerate(solve_lines)
            if _OF_CMD.match(line)
        )
    ]
    lines = [
        shebang,
        *directives,
        "",
        *modules,
        'cd "${SLURM_SUBMIT_DIR:-$PWD}"',
        "set -e",
        "set -o pipefail",
        *ompi_exports,
        of_cmd_line,
        "",
        *_yplus_postprocess_lines(solver_module, image_match.group(2)),
        "",
    ]
    return "\n".join(lines)


def run_yplus_only(
    remote_case_dir: str, case_dir: Path, config: ClusterConfig
) -> None:
    """Run only yPlus post-processing for an existing remote solver case."""
    case_dir.mkdir(parents=True, exist_ok=True)
    print(f"Local output directory: {case_dir}")
    runner = ClusterRunner(config)
    if not runner.check_connectivity():
        raise ConnectionError("Could not authenticate to the configured OpenFOAM cluster.")

    control_dict = case_dir / "system" / "controlDict"
    solve_script = case_dir / "solve.slurm"
    for remote_name, local_path in (
        ("system/controlDict", control_dict),
        ("solve.slurm", solve_script),
    ):
        if not runner.download_dir(
            posixpath.join(remote_case_dir, remote_name), str(local_path)
        ):
            raise RuntimeError(f"Could not download remote case file: {remote_name}")
    solver_module = _read_solver_module(control_dict)

    with tempfile.TemporaryDirectory(prefix="yplus_only_") as temporary_dir:
        upload_dir = Path(temporary_dir)
        (upload_dir / "yplus_only.slurm").write_text(
            _build_yplus_only_slurm(solve_script, solver_module),
            encoding="utf-8",
            newline="\n",
        )
        if not runner.upload_case(str(upload_dir), remote_case_dir, exclude_patterns=()):
            raise RuntimeError("Could not upload the yPlus-only SLURM script.")

    job_id = runner.submit_job(remote_case_dir, "yplus_only.slurm")
    if not job_id:
        raise RuntimeError("Could not submit the yPlus-only post-processing job.")
    if not runner.wait_for_job(job_id, phase_name="yPlus post-processing"):
        raise RuntimeError(f"yPlus post-processing job {job_id} did not complete successfully.")

    _download_solver_outputs(
        runner, remote_case_dir, case_dir, include_yplus_job_logs=True
    )
    yplus_path = _download_latest_yplus(runner, remote_case_dir, case_dir)
    coefficients = parse_force_coeff_history(_force_coeff_path(case_dir))
    print_force_coefficient_summary(coefficients)
    _analyze_downloaded_yplus(case_dir, yplus_path)


def run_case(
    mesh_case_dir: Path,
    case_dir: Path,
    config: ClusterConfig,
    aoa_deg: float = AOA_DEG,
) -> None:
    """Generate, submit, wait for, and download the solve diagnostics."""
    validate_mesh_case(mesh_case_dir)
    if case_dir.resolve() == mesh_case_dir.resolve():
        raise ValueError(
            "The solver case directory must differ from the downloaded mesh directory."
        )
    if case_dir.exists():
        raise FileExistsError(
            f"Solver case directory already exists: {case_dir}. "
            "Choose a new --case-dir rather than overwriting it."
        )

    print(f"Local solver case: {case_dir}")
    runner = ClusterRunner(config)
    if not runner.check_connectivity():
        raise ConnectionError("Could not authenticate to the configured OpenFOAM cluster.")

    generate_solver_case(mesh_case_dir, case_dir, aoa_deg=aoa_deg)
    runner.generate_solve_slurm(str(case_dir), config.n_cores, aoa_deg)
    solve_script = case_dir / "solve.slurm"
    add_timing_and_yplus_postprocess(solve_script, config)

    remote_case_dir = posixpath.join(
        config.remote_base_dir, "mesh_case_solves", _new_run_id()
    )
    upload_excludes = tuple(
        pattern
        for pattern in runner.DEFAULT_UPLOAD_EXCLUDES
        if pattern != "constant/polyMesh"
    )
    if not runner.upload_case(
        str(case_dir), remote_case_dir, exclude_patterns=upload_excludes
    ):
        raise RuntimeError("Could not upload the generated solver case.")

    job_id = runner.submit_job(remote_case_dir, "solve.slurm")
    if not job_id:
        raise RuntimeError("Could not submit the OpenFOAM solve job.")
    if not runner.wait_for_job(job_id, phase_name="mesh-case solve"):
        raise RuntimeError(f"OpenFOAM solve job {job_id} did not complete successfully.")

    _download_solver_outputs(
        runner, remote_case_dir, case_dir, include_solve_wall_time=True
    )
    yplus_path = _download_latest_yplus(runner, remote_case_dir, case_dir)
    yplus = _analyze_downloaded_yplus(case_dir, yplus_path)
    wall_time = float((case_dir / "solve_wall_time_seconds.txt").read_text(encoding="utf-8"))
    residuals = parse_final_residuals(
        (case_dir / "log.solve").read_text(encoding="utf-8", errors="replace")
    )
    coefficients = parse_force_coeff_history(_force_coeff_path(case_dir))
    print_solver_summary(
        _mesh_cell_count(case_dir), wall_time, residuals, coefficients, yplus
    )
    if yplus is not None:
        print_yplus_distribution(yplus)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mesh_case_dir",
        type=Path,
        nargs="?",
        help="Downloaded OpenFOAM case containing constant/polyMesh.",
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        help="Local output directory for the generated solver case.",
    )
    parser.add_argument(
        "--aoa-deg",
        type=float,
        default=AOA_DEG,
        help="Freestream angle of attack in degrees (default: unchanged 0.0).",
    )
    parser.add_argument(
        "--node",
        type=_parse_node_name,
        help="SLURM compute node to request (default: configured cluster node).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned upload and SLURM workflow without writing or connecting.",
    )
    parser.add_argument(
        "--yplus-only",
        action="store_true",
        help="Run yPlus post-processing and report force coefficients from an existing remote case.",
    )
    parser.add_argument(
        "--remote-case",
        help="Existing cluster case directory used with --yplus-only.",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.aoa_deg):
        parser.error("--aoa-deg must be finite")
    aoa_deg = float(args.aoa_deg)

    config = ClusterConfig(n_cores=N_CORES)
    if args.node:
        config.node_list = args.node

    if args.yplus_only:
        if not args.remote_case:
            parser.error("--remote-case is required with --yplus-only.")
        if args.case_dir is None:
            parser.error("--case-dir is required with --yplus-only for local downloads.")
        if args.mesh_case_dir is not None:
            parser.error("Do not provide mesh_case_dir with --yplus-only.")
        if args.dry_run:
            parser.error("--dry-run cannot be combined with --yplus-only.")
        case_dir = args.case_dir.expanduser().resolve()
        password = os.environ.get("OPENFOAM_CLUSTER_PASSWORD")
        if not password:
            parser.error("OPENFOAM_CLUSTER_PASSWORD must be set for cluster submission.")
        config.ssh_password = password
        run_yplus_only(args.remote_case, case_dir, config)
        return 0

    if args.remote_case:
        parser.error("--remote-case can only be used with --yplus-only.")
    if args.mesh_case_dir is None:
        parser.error("mesh_case_dir is required unless --yplus-only is selected.")
    mesh_case_dir = args.mesh_case_dir.expanduser().resolve()
    validate_mesh_case(mesh_case_dir)
    case_dir = args.case_dir.expanduser().resolve() if args.case_dir else _default_case_dir(
        mesh_case_dir
    )
    if case_dir == mesh_case_dir:
        parser.error("The solver case directory must differ from the downloaded mesh directory.")
    if args.case_dir and case_dir.exists():
        parser.error(
            f"Solver case directory already exists: {case_dir}. "
            "Choose a new --case-dir rather than overwriting it."
        )
    if args.dry_run:
        _print_dry_run(mesh_case_dir, case_dir, config, aoa_deg=aoa_deg)
        return 0

    password = os.environ.get("OPENFOAM_CLUSTER_PASSWORD")
    if not password:
        parser.error("OPENFOAM_CLUSTER_PASSWORD must be set for cluster submission.")
    config.ssh_password = password
    run_case(mesh_case_dir, case_dir, config, aoa_deg=aoa_deg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
