import os
import shutil
import time
from pathlib import Path

os.environ["COMPUTE_PROFILE"] = "local"

import numpy as np

from multi_fidelity_campaign import build_wing_from_vector, wing_to_stl
from modules.openfoam_runner.compute_profiles import get_compute_profile
from modules.openfoam_runner.runner import OpenFOAMRunner


X = np.array(
    [1.0, 0.5, -1.0, 10.0, 0.12, 0.02, 0.4, 0.12, 0.02],
    dtype=float,
)
TARGET_AREA = 0.3889
AOA_DEG = 4.0
CACHED_MESH_PREFIX = "592042c2"


def find_cached_mesh() -> Path:
    source_root = Path("results/of_runs/mesh_only_explicit")
    matches = sorted(
        path
        for path in source_root.glob("mesh_*")
        if path.is_dir() and path.name.startswith(f"mesh_{CACHED_MESH_PREFIX}")
    )
    if not matches:
        raise RuntimeError(
            f"No cached mesh with prefix {CACHED_MESH_PREFIX} found under {source_root}"
        )
    return matches[0]


def main() -> None:
    profile = get_compute_profile("local")
    print(f"compute_profile={profile.name}")
    print(f"execution_mode=local")
    work = Path("results/of_runs/solve_once")
    work.mkdir(parents=True, exist_ok=True)

    wing = build_wing_from_vector(X, target_area=TARGET_AREA)
    mean_chord = (wing.root_chord + wing.tip_chord) / 2.0
    actual_area = 0.5 * (wing.root_chord + wing.tip_chord) * wing.span

    stl_info = wing_to_stl(
        wing,
        work / "wing_surface.stl",
        target_area=TARGET_AREA,
    )
    if not stl_info:
        raise RuntimeError("Geometry generation failed")

    cached_mesh = find_cached_mesh()
    local_mesh = work / cached_mesh.name
    if not local_mesh.exists():
        shutil.copytree(cached_mesh, local_mesh)

    runner = OpenFOAMRunner(
        base_work_dir=str(work),
        stl_info=stl_info,
        velocity_mag=20.0,
        ref_area=actual_area / 2.0,
        ref_length=0.4,
        n_cores=profile.n_cores,
        execution_mode="local",
        mean_chord=mean_chord,
        kinematic_viscosity=1.5e-05,
        compute_profile=profile,
    )

    quality = runner._validate_mesh_once(str(local_mesh), None)
    if not quality.get("valid"):
        raise RuntimeError(
            f"Cached mesh failed the local quality gate: {quality.get('reason')}"
        )

    started = time.perf_counter()
    results = runner._run_solve_cases_local(
        aoa_list=[AOA_DEG],
        mesh_flag=quality.get("mesh_quality_flag", "ok"),
        base_dir=str(local_mesh),
        mesh_settings={},
        solver_settings=None,
        ref_area=actual_area / 2.0,
        ref_length=0.4,
        n_cells=quality.get("n_cells"),
    )
    wall_time = time.perf_counter() - started

    result = results.get(AOA_DEG)
    if not isinstance(result, dict):
        raise RuntimeError(f"Local solve failed at AoA={AOA_DEG:.1f} deg")

    print(f"profile={result.get('profile')}")
    print(f"data_version={result.get('data_version')}")
    print(f"n_cells={result.get('n_cells')}")
    print(f"n_procs={runner.n_cores}")
    print(f"iterations={result.get('iterations')}")
    print(f"converged={str(bool(result.get('converged'))).lower()}")
    print(f"stop_reason={result.get('stop_reason')}")
    if profile.convergence_mean_shift_limit is None:
        print(f"spread_limit={profile.convergence_spread_limit}")
        print(f"spread={result.get('spread')}")
    else:
        print(f"mean_ld_last_100={result.get('ld')}")
        print(f"ld_last={result.get('ld_last')}")
        print(f"shift={result.get('shift')}")
        print(f"range={result.get('range')}")
        print(f"hold_count={result.get('hold_count')}")
    print(f"Cl={result.get('cl')}")
    print(f"Cd={result.get('cd')}")
    print(f"wall_time_s={float(result.get('wall_time_s') or wall_time):.3f}")
    print(f"yplus_mean={result.get('yplus_mean')}")
    print(f"yplus_max={result.get('yplus_max')}")


if __name__ == "__main__":
    main()
