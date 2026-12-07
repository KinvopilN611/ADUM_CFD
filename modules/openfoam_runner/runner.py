import os
import hashlib
import subprocess
import shutil
import re
import json
import copy
import time
import shlex
from dataclasses import asdict, dataclass, field
from pathlib import Path
from .case_generator import (
    CaseGenerator,
    MeshGenerator,
    MeshConfig,
    MeshCapError,
    choose_mesh_config,
    compute_mesh_config_hash,
    estimate_mesh_cells,
    hard_max_final_cells,
    load_estimate_correction_factor,
    record_estimate_ratios,
)
from .extractor import Extractor
from .cluster_runner import ClusterRunner, ClusterConfig
from .parse_mesh_summary import (
    faces_with_layers_histogram, is_minor_check_mesh_failure, parse_mesh_summary,
)
import logging

logger = logging.getLogger(__name__)


@dataclass
class MeshTelemetry:
    total_wall_time_s: float = 0.0
    probe_time_s: float = 0.0
    full_mesh_time_s: float = 0.0
    retry_time_s: float = 0.0
    upload_time_s: float = 0.0
    download_time_s: float = 0.0
    slurm_jobs: int = 0
    final_divisions: tuple[int, int, int] | None = None
    cell_count: int = 0
    wing_layer_coverage: float = 0.0
    wing_avg_layers: float = 0.0
    floor_limited: bool = False
    degraded: bool = False

    def summary(self) -> str:
        divs_str = f"({self.final_divisions[0]}, {self.final_divisions[1]}, {self.final_divisions[2]})" if self.final_divisions else "n/a"
        return (
            f"[MeshTelemetry] Total wall time: {self.total_wall_time_s:.1f}s | "
            f"Phases: probe={self.probe_time_s:.1f}s, full_mesh={self.full_mesh_time_s:.1f}s, "
            f"retry={self.retry_time_s:.1f}s, upload={self.upload_time_s:.1f}s, download={self.download_time_s:.1f}s | "
            f"SLURM jobs: {self.slurm_jobs} | Final divisions: {divs_str} | Cells: {self.cell_count:,} | "
            f"Wing coverage: {self.wing_layer_coverage:.1%} | Avg layers: {self.wing_avg_layers:.2f} | "
            f"floor_limited={self.floor_limited} | degraded={self.degraded}"
        )


@dataclass
class PatchLayerStats:
    faces: int = 0
    average_layers: float = 0.0
    overall_thickness_m: float | None = None
    overall_thickness_percent: float | None = None
    coverage_fraction: float | None = None
    min_thickness_m: float | None = None
    max_thickness_m: float | None = None


@dataclass
class LayerReport:
    patches: dict[str, PatchLayerStats] = field(default_factory=dict)
    extruding_faces: int | None = None
    total_extrusion_faces: int | None = None
    final_extrusion_percent: float | None = None
    n_cells: int = 0
    castellated_cells: int = 0
    max_non_ortho: float | None = None
    max_skewness: float | None = None
    check_mesh_passed: bool = False
    failed_checks: list[str] = field(default_factory=list)
    degraded: bool = False
    valid: bool = False
    reasons: list[str] = field(default_factory=list)
    faces_with_layers_histogram: dict[str, int] | None = None
    face_fraction_min_layers: float | None = None
    layer_table_raw: list[str] = field(default_factory=list)
    last_extrusion_line: str | None = None


def _read_layer_histogram(case_dir: Path) -> dict[str, int] | None:
    """wing_surface nSurfaceLayers histogram from mesh_summary.json, else from field files."""
    summary_path = case_dir / "mesh_summary.json"
    try:
        if summary_path.exists():
            histogram = json.loads(summary_path.read_text(encoding="utf-8")).get(
                "faces_with_layers_histogram"
            )
            if histogram:
                return {str(k): int(v) for k, v in histogram.items()}
        return faces_with_layers_histogram(case_dir)
    except Exception as exc:
        logger.warning("Could not read faces-with-layers histogram: %s", exc)
        return None


def parse_layer_statistics(log_path: str, mesh_config: MeshConfig | None = None) -> LayerReport:
    """Parse snappyHexMesh layer stats and neighboring checkMesh output."""
    cfg = mesh_config or MeshConfig()
    path = Path(log_path)
    report = LayerReport()
    if not path.exists():
        report.reasons.append(f"Missing {path.name}")
        return report

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        report.reasons.append(f"Could not read {path.name}: {exc}")
        return report

    table = re.search(
        r"patch\s+faces\s+layers\s+overall thickness\s*\n\s*\[m\]\s+\[%\]\s*\n"
        r"[-\s]+\n(?P<rows>(?:[^\n]+\n?)*)",
        text,
        re.IGNORECASE,
    )
    if table:
        for row in table.group("rows").splitlines():
            match = re.match(
                r"\s*(\S+)\s+(\d+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)",
                row,
            )
            if match:
                report.layer_table_raw.append(row.strip())
                name, faces, average_layers, thickness, thickness_pct = match.groups()
                report.patches[name] = PatchLayerStats(
                    faces=int(faces),
                    average_layers=float(average_layers),
                    overall_thickness_m=float(thickness),
                    overall_thickness_percent=float(thickness_pct),
                )

    extrusion_matches = list(re.finditer(
        r"Extruding\s+(\d+)\s+out of\s+(\d+)\s+faces\s*\(([\d.eE+-]+)%\)[^\n]*", text
    ))
    if extrusion_matches:
        last = extrusion_matches[-1]
        report.last_extrusion_line = last.group(0).strip()
        report.extruding_faces = int(last.group(1))
        report.total_extrusion_faces = int(last.group(2))
        report.final_extrusion_percent = float(last.group(3))
        if "wing_surface" in report.patches:
            report.patches["wing_surface"].coverage_fraction = report.final_extrusion_percent / 100.0

    cell_matches = re.findall(r"(?:Layer mesh|Castellated mesh|Mesh)\s*:\s*cells:(\d+)", text)
    if cell_matches:
        report.n_cells = int(cell_matches[-1])
    first_extrusion = text.find("Extruding ")
    castellated_matches = list(re.finditer(r"(?:Castellated mesh|Mesh)\s*:\s*cells:(\d+)", text))
    before_layer_matches = [match for match in castellated_matches if first_extrusion < 0 or match.start() < first_extrusion]
    report.castellated_cells = int(before_layer_matches[-1].group(1)) if before_layer_matches else 0

    check_path = path.parent / "log.checkMesh"
    check_text = ""
    if check_path.exists():
        try:
            check_text = check_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            report.reasons.append(f"Could not read log.checkMesh: {exc}")
    if not check_text:
        report.reasons.append("Missing checkMesh result")
    else:
        check_cell_matches = re.findall(r"(?:nCells|cells)\s*[:=]\s*(\d+)", check_text, re.IGNORECASE)
        if check_cell_matches:
            report.n_cells = int(check_cell_matches[-1])
        ortho_matches = re.findall(r"Mesh non-orthogonality Max:\s*([\d.eE+-]+)", check_text)
        skew_matches = re.findall(r"Max skewness\s*=\s*([\d.eE+-]+)", check_text)
        if ortho_matches:
            report.max_non_ortho = float(ortho_matches[-1])
        if skew_matches:
            report.max_skewness = float(skew_matches[-1])
        failed_count = re.findall(r"Failed\s+(\d+)\s+mesh checks?", check_text, re.IGNORECASE)
        report.check_mesh_passed = bool(
            re.search(r"\bMesh OK\.", check_text)
            or (failed_count and int(failed_count[-1]) == 0)
        )
        if failed_count and int(failed_count[-1]) > 0:
            report.failed_checks.append(f"checkMesh failed {failed_count[-1]} checks")

    surface = report.patches.get("wing_surface")
    if surface is None:
        report.reasons.append("No wing_surface layer statistics")
    else:
        coverage = surface.coverage_fraction
        if coverage is None or coverage < cfg.wing_surface_accept_coverage:
            report.reasons.append(
                f"wing_surface coverage {coverage!r} < {cfg.wing_surface_accept_coverage:.2f}"
            )
        elif coverage < cfg.wing_surface_min_coverage:
            report.degraded = True
            logger.warning(
                "wing_surface coverage %.1f%% is below the target %.0f%% but above the accept "
                "floor %.0f%%; accepting mesh as degraded",
                coverage * 100,
                cfg.wing_surface_min_coverage * 100,
                cfg.wing_surface_accept_coverage * 100,
            )
        histogram = _read_layer_histogram(path.parent)
        if histogram:
            report.faces_with_layers_histogram = histogram
            total_faces = sum(histogram.values())
            with_layers = sum(
                count for layers, count in histogram.items() if int(layers) >= cfg.min_layers_required
            )
            report.face_fraction_min_layers = with_layers / total_faces if total_faces else None
        fraction = report.face_fraction_min_layers
        fraction_ok = fraction is None or fraction >= cfg.min_face_fraction_with_min_layers
        if not fraction_ok:
            report.degraded = True
        logger.info(
            "Layer gate wing_surface: coverage=%s (min %.1f%%) [%s]; faces with >=%d layers=%s "
            "(min %.1f%%) [%s]; avg_layers=%.3g/%d (logged only, not gating)",
            "n/a" if coverage is None else f"{coverage:.1%}",
            cfg.wing_surface_min_coverage * 100,
            "PASS" if coverage is not None and coverage >= cfg.wing_surface_min_coverage else "FAIL",
            cfg.min_layers_required,
            "n/a" if fraction is None else f"{fraction:.1%}",
            cfg.min_face_fraction_with_min_layers * 100,
            "n/a" if fraction is None else ("PASS" if fraction_ok else "FAIL"),
            surface.average_layers,
            cfg.n_surface_layers,
        )
        if fraction is not None and not fraction_ok:
            logger.warning(
                "Only %.1f%% of wing_surface faces have >=%d layers (< %.1f%%); "
                "accepting mesh as degraded",
                fraction * 100, cfg.min_layers_required, cfg.min_face_fraction_with_min_layers * 100,
            )
        if report.last_extrusion_line or report.layer_table_raw:
            logger.info(
                "snappyHexMesh layer table: %s | last extrusion: %s | histogram: %s",
                report.layer_table_raw, report.last_extrusion_line,
                report.faces_with_layers_histogram if report.faces_with_layers_histogram else "n/a",
            )
    root = report.patches.get("wing_root")
    if root is not None:
        if root.coverage_fraction is not None and root.coverage_fraction < cfg.wing_root_min_coverage:
            report.reasons.append(
                f"wing_root coverage {root.coverage_fraction:.2f} < {cfg.wing_root_min_coverage:.2f}"
            )
        minimum_root_average = cfg.wing_root_min_avg_layer_fraction * cfg.n_surface_layers
        if root.average_layers < minimum_root_average:
            report.reasons.append(
                f"wing_root average layers {root.average_layers:.3g} < {minimum_root_average:.3g} "
                f"(threshold {cfg.wing_root_min_avg_layer_fraction:.0%})"
            )

    # A single checkMesh failure with mildly out-of-range ortho/skew is accepted as degraded.
    minor_check_failure = is_minor_check_mesh_failure(
        report.check_mesh_passed, report.failed_checks, report.max_non_ortho, report.max_skewness
    )
    mild_quality = (
        report.check_mesh_passed
        and report.max_non_ortho is not None and report.max_non_ortho <= 80.0
        and report.max_skewness is not None and report.max_skewness <= 6.0
    )
    if minor_check_failure or mild_quality:
        if (report.max_non_ortho or 0.0) > 70.0 or (report.max_skewness or 0.0) > 4.0 or minor_check_failure:
            report.degraded = True
            logger.warning(
                "checkMesh quality borderline (max_non_ortho=%s, max_skewness=%s); "
                "accepting mesh as degraded",
                report.max_non_ortho, report.max_skewness,
            )
    else:
        if not report.check_mesh_passed:
            report.reasons.append("checkMesh did not pass")
        if report.max_non_ortho is None or report.max_non_ortho > 70.0:
            report.reasons.append("max non-orthogonality missing or > 70")
        if report.max_skewness is None or report.max_skewness > 4.0:
            report.reasons.append("max skewness missing or > 4")
    illegal = re.search(r"Finished meshing with\s+(\d+)\s+illegal faces", text)
    if illegal and int(illegal.group(1)) > 0:
        report.reasons.append(f"snappyHexMesh finished with {int(illegal.group(1))} illegal faces")
    elif not illegal and "Finished meshing without any errors" not in text:
        report.reasons.append("snappyHexMesh did not report a clean finish")
    report.valid = not report.reasons

    for name, stats in report.patches.items():
        cov_str = f"{stats.coverage_fraction:.1%}" if stats.coverage_fraction is not None else "n/a"
        min_cov = cfg.wing_surface_min_coverage if name == "wing_surface" else (cfg.wing_root_min_coverage if name == "wing_root" else None)
        min_avg = cfg.wing_root_min_avg_layer_fraction * cfg.n_surface_layers if name == "wing_root" else None
        
        pass_cov = "PASS" if min_cov is None or (stats.coverage_fraction is not None and stats.coverage_fraction >= min_cov) else "FAIL"
        pass_avg = "PASS" if min_avg is None or stats.average_layers >= min_avg else ("FAIL" if name == "wing_root" else "log-only")

        logger.info(
            "Layer patch %s: coverage=%s (min=%s [%s]) avg_layers=%.3g/%d (min=%.3g [%s]) thickness=%s m",
            name,
            cov_str,
            f"{min_cov:.1%}" if min_cov else "n/a",
            pass_cov,
            stats.average_layers,
            cfg.n_surface_layers,
            min_avg if min_avg is not None else 0.0,
            pass_avg,
            "n/a" if stats.overall_thickness_m is None else f"{stats.overall_thickness_m:.6g}",
        )

    # Diagnostic detection of layer collapse / drop locations
    diagnostics = []
    if re.search(r"medial axis|medialAxis", text, re.IGNORECASE):
        diagnostics.append("medial axis proximity (try increasing max_thick_to_medial_ratio)")
    if re.search(r"pinch|pinched", text, re.IGNORECASE):
        diagnostics.append("trailing edge / sharp edge pinching (try increasing feature_angle)")
    if re.search(r"Displacement truncation|truncat", text, re.IGNORECASE):
        diagnostics.append("displacement truncation / face thickness ratio (try increasing max_face_thickness_ratio)")
    if re.search(r"reduce face-thickness|thickness ratio", text, re.IGNORECASE):
        diagnostics.append("face-thickness ratio reduction")
    if diagnostics:
        logger.warning("Layer defect diagnostics: %s", "; ".join(diagnostics))

    report_path = path.parent / "layer_report.json"
    try:
        report_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not write layer report %s: %s", report_path, exc)
    return report

def mesh_has_wing_patch(case_dir: str) -> bool:
    """Return True if the polyMesh boundary includes a wing surface patch."""
    boundary_path = os.path.join(case_dir, "constant", "polyMesh", "boundary")
    if os.path.exists(boundary_path):
        try:
            with open(boundary_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            return bool(re.search(r"^\s*wing_surface\s*$", content, re.MULTILINE))
        except OSError:
            pass

    # Check mesh_summary.json or layer_report.json if polyMesh wasn't downloaded
    summary_path = os.path.join(case_dir, "mesh_summary.json")
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            if "wing_surface" in summary.get("patches", {}):
                return True
        except (OSError, json.JSONDecodeError):
            pass

    report_path = os.path.join(case_dir, "layer_report.json")
    if os.path.exists(report_path):
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                report = json.load(f)
            if "wing_surface" in report.get("patches", {}):
                return True
        except (OSError, json.JSONDecodeError):
            pass

    log_path = os.path.join(case_dir, "log.snappyHexMesh")
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                log_text = f.read()
            if re.search(r"\bwing_surface\b", log_text):
                return True
        except OSError:
            pass

    return False


def wing_patch_missing_reason(case_dir: str) -> str:
    """Explain a missing wing_surface patch using snappyHexMesh logs when present."""
    log_path = os.path.join(case_dir, "log.snappyHexMesh")
    extra = ""
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                log = f.read()
            removed = bool(re.search(
                r"Removing zero-sized patches:[\s\S]{0,200}?wing_surface",
                log,
            ))
            intersections = re.findall(r"Number of intersected edges\s*:\s*(\d+)", log)
            last_hits = intersections[-1] if intersections else "unknown"
            extra = (
                f" snappyHexMesh finished without error but "
                f"{'removed the empty wing_surface patch' if removed else 'did not keep wing_surface'}; "
                f"last intersected-edge count was {last_hits}. "
                "That usually means the STL never overlapped the mesh "
                "(half-model fluid is y>=0; a wing in y<=0 is invisible to snappy)."
            )
        except OSError:
            pass
    return (
        "Mesh generation finished but wing_surface patch is still missing."
        + extra
    )


def _resolve_stl_surface(stl_info):
    if isinstance(stl_info, (str, os.PathLike)):
        return os.fspath(stl_info)
    if isinstance(stl_info, dict):
        return stl_info.get("surface")
    return None


# ── Mesh Cache ────────────────────────────────────────────────────────────────

def compute_mesh_cache_key(
    stl_info, mesh_config: MeshConfig, adaptive_target_cells: int | None = None
) -> str:
    """Hash STL contents and all effective mesh fields; ignore AoA and solver inputs."""
    h = hashlib.sha256()
    surface_stl = _resolve_stl_surface(stl_info)
    root_stl = stl_info.get("root") if isinstance(stl_info, dict) else None
    for role, stl_path in (("wing_surface", surface_stl), ("wing_root", root_stl)):
        if not stl_path:
            continue
        p = Path(stl_path)
        if not p.is_file():
            raise FileNotFoundError(f"Mesh-key STL not found: {p}")
        content = p.read_bytes()
        h.update(role.encode("utf-8"))
        h.update(len(content).to_bytes(8, "big"))
        h.update(content)
    h.update(compute_mesh_config_hash(mesh_config).encode("utf-8"))
    return h.hexdigest()


_MESH_STAMP_FILE = "mesh_stamp.json"


def _read_mesh_stamp(base_dir: str, expected_key: str) -> dict | None:
    """Return the stamp dict when base_dir holds a valid accepted mesh for *expected_key*."""
    stamp_path = Path(base_dir) / _MESH_STAMP_FILE
    if not stamp_path.exists():
        return None
    try:
        data = json.loads(stamp_path.read_text(encoding="utf-8"))
        if data.get("key") == expected_key and data.get("valid"):
            return data
    except (OSError, json.JSONDecodeError, KeyError):
        pass
    return None


def _write_mesh_stamp(
    base_dir: str,
    key: str,
    quality: dict,
    remote_base_dir: str | None = None,
) -> None:
    """Persist mesh acceptance so subsequent run_sweep calls with the same key skip meshing."""
    stamp: dict = {
        "key": key,
        "valid": bool(quality.get("valid")),
        "mesh_quality_flag": quality.get("mesh_quality_flag", "ok"),
        "n_cells": int(quality.get("n_cells") or 0),
        "avg_layers_wing": float(quality.get("avg_layers_wing") or 0.0),
        "coverage_wing": float(quality.get("coverage_wing") or 0.0),
    }
    if remote_base_dir:
        stamp["remote_base_dir"] = remote_base_dir
    try:
        Path(base_dir).mkdir(parents=True, exist_ok=True)
        (Path(base_dir) / _MESH_STAMP_FILE).write_text(
            json.dumps(stamp, indent=2), encoding="utf-8"
        )
        logger.info(
            "Mesh stamp written (key=%s, flag=%s, n_cells=%d)",
            key, stamp["mesh_quality_flag"], stamp["n_cells"],
        )
    except OSError as exc:
        logger.warning("Could not write mesh stamp to %s: %s", base_dir, exc)


def _try_acquire_mesh_lock(base_dir: str, stale_hours: float = 6.0) -> bool:
    """
    Attempt to acquire an exclusive mesh-generation lock for *base_dir*.
    File-based; compatible with Windows (no fcntl).
    Returns True when the lock is acquired, False when another process holds it.
    """
    lock_path = Path(base_dir + ".lock")
    if lock_path.exists():
        try:
            age_s = time.time() - lock_path.stat().st_mtime
            if age_s > stale_hours * 3600:
                logger.warning(
                    "Removing stale mesh lock (age=%.1f h): %s", age_s / 3600, lock_path
                )
                lock_path.unlink(missing_ok=True)
            else:
                return False
        except OSError:
            return False
    try:
        with open(lock_path, "x", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()}\n{time.time()}\n")
        return True
    except FileExistsError:
        return False


def _release_mesh_lock(base_dir: str) -> None:
    Path(base_dir + ".lock").unlink(missing_ok=True)



def mesh_needs_regeneration(base_dir: str, stl_info) -> tuple[bool, str]:
    """Decide whether an existing base_mesh must be rebuilt."""
    poly_mesh = os.path.join(base_dir, "constant", "polyMesh")
    if not os.path.exists(poly_mesh):
        return True, "no existing mesh"

    if not mesh_has_wing_patch(base_dir):
        return True, "cached mesh is missing wing_surface patch"

    source_stl = _resolve_stl_surface(stl_info)
    case_stl = os.path.join(base_dir, "constant", "triSurface", "wing_surface.stl")
    if not source_stl or not os.path.exists(source_stl):
        return True, f"source STL not found ({source_stl})"
    if not os.path.exists(case_stl):
        return True, "cached mesh has no wing_surface.stl geometry"

    try:
        boundary_mtime = os.path.getmtime(os.path.join(poly_mesh, "boundary"))
        if os.path.getmtime(source_stl) > boundary_mtime:
            return True, "source STL is newer than cached mesh"
    except OSError:
        pass

    return False, ""


def clear_mesh_artifacts(base_dir: str) -> None:
    """Remove mesh outputs so snappyHexMesh can be rerun from scratch."""
    targets = [
        os.path.join(base_dir, "constant", "polyMesh"),
        os.path.join(base_dir, "constant", "triSurface"),
        os.path.join(base_dir, "log.snappyHexMesh"),
        os.path.join(base_dir, "log.blockMesh"),
        os.path.join(base_dir, "log.surfaceFeatures"),
        os.path.join(base_dir, "log.decomposePar"),
    ]
    for path in targets:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass

    # Solver cases clone the old mesh; drop them when the base mesh is rebuilt.
    parent = os.path.dirname(base_dir)
    if os.path.basename(base_dir) == "base_mesh" and os.path.isdir(parent):
        for entry in os.listdir(parent):
            if entry.startswith("case_aoa_"):
                case_dir = os.path.join(parent, entry)
                if os.path.isdir(case_dir):
                    shutil.rmtree(case_dir, ignore_errors=True)


def parse_mesh_quality(case_dir, mesh_config: MeshConfig | None = None):
    """Compatibility wrapper around the detailed layer/checkMesh report."""
    log_path = os.path.join(case_dir, "log.snappyHexMesh")
    report = parse_layer_statistics(log_path, mesh_config)
    surface = report.patches.get("wing_surface")
    return {
        "valid": report.valid,
        "mesh_valid": report.valid,
        "mesh_quality_flag": "degraded" if report.degraded else ("ok" if report.valid else "failed"),
        "degraded": report.degraded,
        "layer_coverage": (surface.coverage_fraction or 0.0) * 100.0 if surface else 0.0,
        "avg_layers": surface.average_layers if surface else 0.0,
        "coverage_wing": surface.coverage_fraction if surface else 0.0,
        "avg_layers_wing": surface.average_layers if surface else 0.0,
        "face_fraction_min_layers": report.face_fraction_min_layers,
        "reason": "; ".join(report.reasons),
        "warnings": report.failed_checks,
        "report": asdict(report),
        "n_cells": report.n_cells,
        "castellated_cells": report.castellated_cells,
        "max_non_ortho": report.max_non_ortho,
        "max_skewness": report.max_skewness,
        "coverage_wing": (surface.coverage_fraction if surface else None),
        "avg_layers_wing": (surface.average_layers if surface else None),
        "coverage_root": (
            report.patches["wing_root"].coverage_fraction
            if "wing_root" in report.patches else None
        ),
        "total_layer_thickness": (
            surface.overall_thickness_m if surface else None
        ),
    }

class OpenFOAMRunner:
    """
    Orchestrates OpenFOAM meshing and solver execution.

    Supports two execution modes:
      - "local"  : runs via WSL on the local machine (default, existing behaviour)
      - "cluster": uploads cases to an HPC cluster, submits SLURM jobs, downloads results
    """

    def __init__(self, base_work_dir, stl_info=None, velocity_mag=20.0, ref_area=0.3,
                 ref_length=0.4, n_cores=4, execution_mode="local",
                 cluster_config=None, mesh_config: MeshConfig = None, stl_path=None):
        self.base_work_dir = base_work_dir
        self.stl_path = stl_info if stl_info is not None else stl_path  # can be string or dict with 'surface'/'root'/'addLayers'
        self.velocity_mag = velocity_mag
        self.ref_area = ref_area
        self.ref_length = ref_length
        self.n_cores = n_cores
        self.execution_mode = execution_mode
        self.mesh_config = copy.deepcopy(mesh_config) if mesh_config else MeshConfig()
        self.last_mesh_quality: dict = {}
        self.last_castellated_cell_count: int = 0

        # Cluster support
        if cluster_config and not isinstance(cluster_config, ClusterConfig):
            cluster_config = ClusterConfig(**cluster_config)
        self.cluster_config = cluster_config
        self._cluster_runner = None
        self._mesh_config_memo = {}
        if self.execution_mode == "cluster":
            if not self.cluster_config:
                raise ValueError("cluster_config is required when execution_mode='cluster'")
            self._cluster_runner = ClusterRunner(self.cluster_config)

    def _validate_mesh_with_retries(self, base_dir: str, mesh_settings, remote_base_dir: str | None = None):
        """Backward-compatible name; mesh validation never triggers a retry."""
        return self._validate_mesh_once(base_dir, remote_base_dir)

    def _validate_mesh_once(
        self,
        base_dir: str,
        remote_base_dir: str | None = None,
    ) -> dict:
        """Validate the single generated mesh without submitting a retry mesh job."""
        quality = parse_mesh_quality(base_dir, self.mesh_config)
        quality["retries_used"] = 0
        if self.last_castellated_cell_count:
            quality["castellated_cells"] = self.last_castellated_cell_count
        if quality["valid"] and quality.get("degraded"):
            quality["mesh_quality_flag"] = "degraded"
        elif quality["valid"]:
            quality["mesh_quality_flag"] = "ok"
        else:
            quality["mesh_quality_flag"] = "failed"
        self.last_mesh_quality = quality
        return quality

    @staticmethod
    def _write_retry_count(base_dir: str, retries_used: int) -> None:
        report_path = Path(base_dir) / "layer_report.json"
        if not report_path.exists():
            return
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["retries_used"] = int(retries_used)
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Could not update retry count in %s: %s", report_path, exc)

    # ── Environment Checks ───────────────────────────────────────────────

    def check_environment(self):
        """Checks the execution environment (WSL for local, SSH for cluster)."""
        if self.execution_mode == "cluster":
            return self._check_cluster_environment()
        return self._check_local_environment()

    def _check_local_environment(self):
        """Checks if WSL and OpenFOAM are accessible."""
        print("Checking WSL and OpenFOAM environment...")
        try:
            subprocess.run(["wsl", "echo", "WSL is working"], check=True, capture_output=True)
        except Exception:
            print("CRITICAL: WSL is not working or not installed.")
            return False

        check_script = (
            "{ source /opt/OpenFOAM/OpenFOAM-11/etc/bashrc || "
            "  source /opt/openfoam11/etc/bashrc || "
            "  source /usr/lib/openfoam/openfoam11/etc/bashrc || "
            "  echo 'OF_NOT_FOUND'; } && "
            "which blockMesh || echo 'BLOCKMESH_NOT_FOUND'"
        )
        try:
            res = subprocess.run(["wsl", "bash", "-c", check_script], capture_output=True, text=True)
            stdout = res.stdout.strip()
            if "OF_NOT_FOUND" in stdout:
                print("WARNING: Could not source OpenFOAM bashrc. Check paths in runner.py.")
            if "BLOCKMESH_NOT_FOUND" in stdout or not stdout:
                print("CRITICAL: 'blockMesh' command not found. Environment not sourced.")
                return False
        except Exception as e:
            print(f"Error checking OpenFOAM: {e}")
            return False

        print("Environment seems OK.")
        return True

    def _check_cluster_environment(self):
        """Checks SSH connectivity to the cluster."""
        print(f"Checking cluster connectivity to {self.cluster_config.ssh_target}...")
        if self._cluster_runner.check_connectivity():
            print("Cluster environment OK.")
            return True
        print("CRITICAL: Cannot connect to cluster via SSH.")
        return False

    def ensure_mesh(self, geometry, cfg: MeshConfig) -> dict:
        """Create or reuse one validated master mesh for this geometry and MeshConfig.

        max_final_cells is a soft target (WARNING + "oversize" flag, solve continues);
        above hard_max_final_cells one remesh with the measured actual/estimate ratio is
        allowed (allow_remesh_on_cap_exceeded), otherwise MeshCapError is raised.
        """
        base = copy.deepcopy(cfg)
        if not base.estimate_history_path:
            base.estimate_history_path = str(
                Path(self.base_work_dir).parent / "mesh_estimate_history.json"
            )
        base.estimate_correction_factor = load_estimate_correction_factor(base)

        # The correction factor drifts as history grows; reuse the config chosen for this
        # geometry so later AoA calls hit the master mesh instead of re-selecting.
        memo = self._mesh_config_memo
        memo_key = compute_mesh_cache_key(geometry, cfg)
        selected = memo.get(memo_key) or choose_mesh_config(geometry, base)
        remeshed = False
        total_mesh_jobs = 0

        while True:
            mesh = self._ensure_mesh_once(geometry, selected)
            total_mesh_jobs += mesh["mesh_jobs"]
            mesh["mesh_jobs"] = total_mesh_jobs
            actual_cells = int(mesh["quality"].get("n_cells", 0) or 0)
            soft_cap = selected.max_final_cells
            hard_cap = hard_max_final_cells(selected)
            estimate = mesh["estimate"]
            breakdown = (
                f"estimate(surface={estimate['surface']:,}, wake={estimate['wake']:,}, "
                f"background={estimate['background']:,}, layers={estimate['layers']:,})"
            )

            if actual_cells > soft_cap and actual_cells <= hard_cap:
                logger.warning(
                    "Final mesh exceeds soft cap but is within the hard ceiling: actual=%s, "
                    "soft cap=%s, hard cap=%s; %s; mesh_flag=oversize, continuing to solve",
                    f"{actual_cells:,}", f"{soft_cap:,}", f"{hard_cap:,}", breakdown,
                )
                mesh["quality"]["mesh_quality_flag"] = "oversize"
            if actual_cells <= hard_cap:
                memo[memo_key] = selected
                return mesh

            logger.error(
                "Final mesh exceeds hard cap: actual=%s, soft cap=%s, hard cap=%s; %s; "
                "mesh_key=%s",
                f"{actual_cells:,}", f"{soft_cap:,}", f"{hard_cap:,}", breakdown,
                mesh["mesh_key"],
            )
            logger.error(
                "Mesh cap telemetry: mesh_jobs=%d, final_cells=%s/%s, "
                "layer_coverage=%.1f%%, avg_layers=%.2f, mesh_quality_flag=%s, "
                "mesh_time=%.1fs, cache_hit=%s",
                total_mesh_jobs,
                f"{actual_cells:,}",
                f"{soft_cap:,}",
                mesh["quality"].get("layer_coverage", 0.0),
                mesh["quality"].get("avg_layers", 0.0),
                mesh["quality"].get("mesh_quality_flag", "failed"),
                mesh["mesh_time_s"],
                mesh["cache_hit"],
            )
            if remeshed or not selected.allow_remesh_on_cap_exceeded:
                raise MeshCapError(
                    f"Mesh cap exceeded: final mesh has {actual_cells:,} cells "
                    f"(max_final_cells={soft_cap:,}, hard={hard_cap:,}); {breakdown}. "
                    "Sweep stopped without starting solve jobs."
                )

            # Rescale the target with the measured actual/estimate ratio and re-select.
            reduced_config = copy.deepcopy(base)
            reduced_config.estimate_correction_factor = actual_cells / max(1, estimate["final"])
            logger.warning(
                "Remeshing once with measured correction factor %.3f",
                reduced_config.estimate_correction_factor,
            )
            selected = choose_mesh_config(geometry, reduced_config)
            if compute_mesh_cache_key(geometry, selected) == mesh["mesh_key"]:
                raise MeshCapError(
                    "Mesh cap exceeded and deterministic selection produced no lower-resolution "
                    "configuration; no remesh was submitted."
                )
            remeshed = True

    def _ensure_mesh_once(self, geometry, cfg: MeshConfig) -> dict:
        mesh_key = compute_mesh_cache_key(geometry, cfg)
        local_dir = Path(self.base_work_dir) / f"mesh_{mesh_key}"
        local_dir.mkdir(parents=True, exist_ok=True)
        remote_sweep_dir = None
        remote_dir = None
        if self.execution_mode == "cluster":
            remote_sweep_dir = (
                f"{self.cluster_config.remote_base_dir.rstrip('/')}/"
                f"{os.path.basename(os.path.normpath(self.base_work_dir))}"
            )
            remote_dir = f"{remote_sweep_dir}/mesh_{mesh_key}"

        def cached_mesh() -> dict | None:
            summary_path = local_dir / "mesh_summary.json"
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
            if (
                summary.get("mesh_key") != mesh_key
                or not (summary.get("check_mesh_passed") or summary.get("check_mesh_minor_failure"))
                or int(summary.get("n_cells", 0) or 0) <= 0
                or not summary.get("valid")
                or "wing_surface" not in summary.get("patches", {})
            ):
                return None

            if self.execution_mode == "cluster":
                remote_mesh = f"{remote_dir}/constant/polyMesh"
                remote_check = self._cluster_runner.run_remote(
                    f"test -d {shlex.quote(remote_mesh)}"
                )
                if remote_check.returncode != 0:
                    return None
            elif not (local_dir / "constant" / "polyMesh").is_dir():
                return None

            quality = {
                "valid": True,
                "mesh_valid": True,
                "mesh_quality_flag": summary.get("mesh_quality_flag", "ok"),
                "n_cells": int(summary["n_cells"]),
                "castellated_cells": int(summary.get("castellated_cells", 0) or 0),
                "coverage_wing": float(summary.get("coverage_wing", 0.0) or 0.0),
                "avg_layers_wing": float(summary.get("avg_layers_wing", 0.0) or 0.0),
                "layer_coverage": float(summary.get("coverage_wing", 0.0) or 0.0) * 100,
                "avg_layers": float(summary.get("avg_layers_wing", 0.0) or 0.0),
                "reason": "",
                "warnings": [],
            }
            saved_seconds = float(summary.get("mesh_time_s", 0.0) or 0.0)
            logger.info(
                "Mesh cache HIT (key=%s); mesh_jobs=0, final_cells=%s/%s, "
                "layer_coverage=%.1f%%, avg_layers=%.2f, mesh_quality_flag=%s, "
                "mesh_time=0.0s, cache_savings=%.1fs",
                mesh_key,
                f"{quality['n_cells']:,}",
                f"{cfg.max_final_cells:,}",
                quality["layer_coverage"],
                quality["avg_layers"],
                quality["mesh_quality_flag"],
                saved_seconds,
            )
            return {
                "mesh_key": mesh_key,
                "local_dir": str(local_dir),
                "remote_dir": remote_dir,
                "mesh_job_id": None,
                "quality": quality,
                "estimate": summary.get("estimated_components") or estimate_mesh_cells(geometry, cfg),
                "mesh_time_s": 0.0,
                "cache_hit": True,
                "cache_savings_s": saved_seconds,
                "mesh_jobs": 0,
                "mesh_config": cfg,
            }

        if cached := cached_mesh():
            return cached
        if not _try_acquire_mesh_lock(str(local_dir)):
            raise RuntimeError(
                f"Mesh generation is locked for key {mesh_key}; another run may be meshing it. "
                "No duplicate mesh job was submitted."
            )

        try:
            if cached := cached_mesh():
                return cached
            if local_dir.exists():
                shutil.rmtree(local_dir)
            local_dir.mkdir(parents=True)

            estimate = estimate_mesh_cells(geometry, cfg)
            surface_stl = _resolve_stl_surface(geometry)
            root_stl = geometry.get("root") if isinstance(geometry, dict) else None
            generator_geometry = {
                "surface": str(surface_stl),
                "root": str(root_stl) if root_stl else None,
            }
            generator = MeshGenerator(
                str(local_dir),
                generator_geometry,
                mesh_config=copy.deepcopy(cfg),
            )
            start = time.perf_counter()
            generator.generate({}, n_cores=self.n_cores)
            job_id = None

            if self.execution_mode == "cluster":
                job_id = self._cluster_runner.submit_mesh_remote(
                    str(local_dir), remote_dir, self.cluster_config.n_cores
                )
                if not job_id:
                    raise RuntimeError(f"Could not submit master mesh job for key {mesh_key}.")
                if not self._cluster_runner.finish_mesh_remote(
                    str(local_dir),
                    remote_dir,
                    job_id,
                    download_poly_mesh=False,
                ):
                    raise RuntimeError(
                        f"Master mesh job {job_id} failed for key {mesh_key}; "
                        f"inspect {local_dir / 'log_mesh.out'} and cluster logs."
                    )
            elif not self._execute_bash_script(str(local_dir), "Allmesh"):
                raise RuntimeError(f"Local mesh generation failed for key {mesh_key}.")

            mesh_time_s = time.perf_counter() - start
            summary = parse_mesh_summary(local_dir)
            summary["mesh_key"] = mesh_key
            summary["mesh_time_s"] = mesh_time_s
            summary["estimated_components"] = estimate
            summary["max_final_cells"] = cfg.max_final_cells
            if not (local_dir / "mesh_summary.json").exists() or self.execution_mode != "cluster":
                temporary = local_dir / "mesh_summary.json.tmp"
                temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                temporary.replace(local_dir / "mesh_summary.json")
            else:
                summary = json.loads(
                    (local_dir / "mesh_summary.json").read_text(encoding="utf-8")
                )
                summary.update({
                    "mesh_key": mesh_key,
                    "mesh_time_s": mesh_time_s,
                    "estimated_components": estimate,
                    "max_final_cells": cfg.max_final_cells,
                })

            final_cells = int(summary.get("n_cells", 0) or 0)
            if final_cells <= 0:
                raise RuntimeError(
                    f"mesh_summary.json contains no final cell count for key {mesh_key}; "
                    "sweep stopped without remeshing."
                )

            quality = self._validate_mesh_once(
                str(local_dir),
                remote_dir if self.execution_mode == "cluster" else None,
            )
            summary.update({
                "valid": bool(quality["valid"]),
                "mesh_quality_flag": quality["mesh_quality_flag"],
                "coverage_wing": quality.get("coverage_wing", 0.0),
                "avg_layers_wing": quality.get("avg_layers_wing", 0.0),
                "face_fraction_min_layers": quality.get("face_fraction_min_layers"),
            })
            temporary = local_dir / "mesh_summary.json.tmp"
            temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            temporary.replace(local_dir / "mesh_summary.json")

            ratios = record_estimate_ratios(cfg, estimate, summary, mesh_key)
            if ratios:
                logger.info(
                    "Estimator calibration: final actual/estimate=%.3f (%s/%s); "
                    "castellated actual/estimate=%s; layers actual/estimate=%s",
                    ratios["final_ratio"],
                    f"{ratios['final_actual']:,}", f"{ratios['final_estimate']:,}",
                    f"{ratios['castellated_ratio']:.3f}" if "castellated_ratio" in ratios else "n/a",
                    f"{ratios['layers_ratio']:.3f}" if "layers_ratio" in ratios else "n/a",
                )

            if final_cells > hard_max_final_cells(cfg):
                # ensure_mesh() decides between remesh and error before any gate matters
                return {
                    "mesh_key": mesh_key,
                    "local_dir": str(local_dir),
                    "remote_dir": remote_dir,
                    "mesh_job_id": job_id,
                    "quality": {**quality, "n_cells": final_cells},
                    "estimate": estimate,
                    "mesh_time_s": mesh_time_s,
                    "cache_hit": False,
                    "cache_savings_s": 0.0,
                    "mesh_jobs": 1,
                    "mesh_config": cfg,
                }
            if not (summary.get("check_mesh_passed") or summary.get("check_mesh_minor_failure")):
                raise RuntimeError(
                    f"Mesh checkMesh failed or mesh_summary.json is invalid for key {mesh_key}; "
                    "sweep stopped without remeshing."
                )
            if not quality["valid"]:
                raise RuntimeError(
                    f"Mesh quality gate failed for key {mesh_key}: {quality.get('reason')}; "
                    "sweep stopped without remeshing."
                )

            logger.info(
                "Mesh validated: mesh_jobs=1, final_cells=%s/%s, layer_coverage=%.1f%%, "
                "avg_layers=%.2f, mesh_quality_flag=%s, mesh_time=%.1fs",
                f"{final_cells:,}",
                f"{cfg.max_final_cells:,}",
                quality.get("layer_coverage", 0.0),
                quality.get("avg_layers", 0.0),
                quality["mesh_quality_flag"],
                mesh_time_s,
            )
            return {
                "mesh_key": mesh_key,
                "local_dir": str(local_dir),
                "remote_dir": remote_dir,
                "mesh_job_id": job_id,
                "quality": {**quality, "n_cells": final_cells},
                "estimate": estimate,
                "mesh_time_s": mesh_time_s,
                "cache_hit": False,
                "cache_savings_s": 0.0,
                "mesh_jobs": 1,
                "mesh_config": cfg,
            }
        finally:
            _release_mesh_lock(str(local_dir))

    def create_angle_case(
        self,
        mesh: dict,
        aoa: float,
        solver_settings=None,
        ref_area=None,
        ref_length=None,
    ) -> tuple[str, str]:
        case_name = f"case_aoa_{aoa}"
        case_dir = os.path.join(self.base_work_dir, case_name)
        generator = CaseGenerator(mesh["local_dir"], case_dir)
        generator.generate_case(
            aoa=aoa,
            velocity_mag=self.velocity_mag,
            solver_settings=solver_settings,
            ref_area=ref_area or self.ref_area,
            ref_length=ref_length or self.ref_length,
            n_cores=self.n_cores,
        )
        return case_name, case_dir

    def _run_angle_cases_cluster(
        self,
        aoa_list,
        mesh,
        solver_settings,
        ref_area,
        ref_length,
    ) -> dict:
        cluster = self._cluster_runner
        remote_sweep_dir = mesh["remote_dir"].rsplit("/", 1)[0]
        pending = {}
        results = {}

        for aoa in aoa_list:
            case_name, case_dir = self.create_angle_case(
                mesh, aoa, solver_settings, ref_area, ref_length
            )
            remote_case_dir = f"{remote_sweep_dir}/{case_name}"
            cluster.generate_solve_slurm(
                case_dir,
                self.cluster_config.n_cores,
                aoa,
                master_mesh_dir=mesh["remote_dir"],
            )
            if not cluster.upload_case(case_dir, remote_case_dir):
                logger.error("AoA %s case upload failed; no solve job submitted", aoa)
                results[aoa] = None
                continue
            job_id = cluster.submit_job(
                remote_case_dir,
                "solve.slurm",
                dependency=mesh["mesh_job_id"],
            )
            if not job_id:
                logger.error("AoA %s solve job submission failed", aoa)
                results[aoa] = None
                continue
            pending[aoa] = (job_id, case_name, case_dir, remote_case_dir)

        for aoa, (job_id, case_name, case_dir, remote_case_dir) in pending.items():
            try:
                if not cluster.wait_for_job(job_id, phase_name=f"solve_aoa{aoa:.0f}"):
                    results[aoa] = None
                    continue
                remote_pp = f"{remote_case_dir}/postProcessing"
                local_pp = os.path.join(case_dir, "postProcessing")
                if not cluster.download_dir(remote_pp, local_pp):
                    results[aoa] = None
                    continue
                coeffs = Extractor(case_dir).get_force_coeffs()
                if not coeffs:
                    results[aoa] = None
                    continue
                results[aoa] = {
                    "cl": float(coeffs.get("Cl", coeffs.get("cl", coeffs.get("CL", 0.0)))),
                    "cd": float(coeffs.get("Cd", coeffs.get("cd", coeffs.get("CD", 0.0)))),
                    "cm": float(coeffs.get("Cm", coeffs.get("cm", coeffs.get("CM", 0.0)))),
                    "converged": bool(coeffs.get("IsConverged", False)),
                    "mesh_quality_flag": mesh["quality"]["mesh_quality_flag"],
                }
            finally:
                shutil.rmtree(case_dir, ignore_errors=True)

        logger.info(
            "AoA sweep telemetry: mesh_jobs=%d, solve_jobs=%d, mesh_key=%s, cache_hit=%s",
            mesh["mesh_jobs"],
            len(pending),
            mesh["mesh_key"],
            mesh["cache_hit"],
        )
        return results

    # ── Main Entry Point ─────────────────────────────────────────────────

    def run_sweep(self, aoa_list, mesh_settings=None, solver_settings=None,
                  ref_area=None, ref_length=None,
                  use_adaptive_cell_count: bool = False,
                  target_cells: int = 5_000_000,
                  cell_tolerance: float = 0.05):
        """
        Runs an Angle of Attack sweep.
        Dispatches to local (WSL) or cluster (SLURM) based on execution_mode.

        Parameters
        ----------
        use_adaptive_cell_count, target_cells, cell_tolerance :
            Deprecated compatibility parameters. Mesh selection is deterministic;
            these values do not start probes or change the selected mesh.
        """
        if not self.check_environment():
            raise EnvironmentError("Execution environment check failed.")
        if use_adaptive_cell_count:
            logger.warning(
                "Adaptive probe meshing was removed; using deterministic MeshConfig cell estimation."
            )

        effective_config = copy.deepcopy(self.mesh_config)
        normalized = MeshGenerator._normalize_mesh_settings(mesh_settings or {})
        for key, value in normalized.items():
            if hasattr(effective_config, key):
                setattr(effective_config, key, value)
            else:
                logger.warning("mesh_settings key '%s' does not exist on MeshConfig; ignored", key)

        mesh = self.ensure_mesh(self.stl_path, effective_config)
        self.mesh_config = mesh["mesh_config"]
        quality = mesh["quality"]
        if not quality.get("valid"):
            raise RuntimeError(
                f"Mesh validation failed; sweep stopped without remeshing: "
                f"{quality.get('reason', 'mesh quality gate failed')}"
            )

        if self.execution_mode == "cluster":
            return self._run_angle_cases_cluster(
                aoa_list=aoa_list,
                mesh=mesh,
                solver_settings=solver_settings,
                ref_area=ref_area,
                ref_length=ref_length,
            )
        return self._run_solve_cases_local(
            aoa_list=aoa_list,
            mesh_flag=quality.get("mesh_quality_flag", "ok"),
            base_dir=mesh["local_dir"],
            mesh_settings=mesh_settings,
            solver_settings=solver_settings,
            ref_area=ref_area,
            ref_length=ref_length,
        )

    # ── Local (WSL) Execution ────────────────────────────────────────────

    def _run_sweep_local(self, aoa_list, mesh_settings, solver_settings,
                         ref_area, ref_length,
                         use_adaptive_cell_count=False, target_cells=5_000_000,
                         cell_tolerance=0.05):
        """Backward-compatible entrypoint for the deterministic local sweep."""
        return self.run_sweep(
            aoa_list,
            mesh_settings=mesh_settings,
            solver_settings=solver_settings,
            ref_area=ref_area,
            ref_length=ref_length,
            use_adaptive_cell_count=use_adaptive_cell_count,
            target_cells=target_cells,
            cell_tolerance=cell_tolerance,
        )

    def _run_solve_cases_local(self, aoa_list, mesh_flag, base_dir, mesh_settings,
                               solver_settings, ref_area, ref_length):
        # 2. Loop through AoA cases
        results = {}
        print(f"\n--- Step 2: Running {len(aoa_list)} AoA Cases ---")
        for aoa in aoa_list:
            case_name = f"case_aoa_{aoa}"
            case_dir = os.path.join(self.base_work_dir, case_name)

            print(f"  > Setting up and solving {case_name}...")

            generator = CaseGenerator(base_dir, case_dir)
            generator.generate_case(
                aoa=aoa,
                velocity_mag=self.velocity_mag,
                mesh_settings=mesh_settings,
                solver_settings=solver_settings,
                ref_area=ref_area or self.ref_area,
                ref_length=ref_length or self.ref_length,
                n_cores=self.n_cores
            )

            if self._execute_bash_script(case_dir, "Allrun"):
                extractor = Extractor(case_dir)
                coeffs = extractor.get_force_coeffs()
                if coeffs:
                    results[aoa] = {
                        "cl": float(coeffs.get("Cl", coeffs.get("cl", coeffs.get("CL", 0.0)))),
                        "cd": float(coeffs.get("Cd", coeffs.get("cd", coeffs.get("CD", 0.0)))),
                        "cm": float(coeffs.get("Cm", coeffs.get("cm", coeffs.get("CM", 0.0)))),
                        "converged": bool(coeffs.get("IsConverged", False)),
                        "mesh_quality_flag": mesh_flag,
                    }
                else:
                    results[aoa] = None
            else:
                print(f"Simulation failed for AoA {aoa}")
                results[aoa] = None

        return results

    # ── Cluster (SLURM) Execution ────────────────────────────────────────

    def _run_sweep_cluster(self, aoa_list, mesh_settings, solver_settings,
                           ref_area, ref_length,
                           use_adaptive_cell_count=False, target_cells=5_000_000,
                           cell_tolerance=0.05):
        """Backward-compatible entrypoint for the deterministic cluster sweep."""
        return self.run_sweep(
            aoa_list,
            mesh_settings=mesh_settings,
            solver_settings=solver_settings,
            ref_area=ref_area,
            ref_length=ref_length,
            use_adaptive_cell_count=use_adaptive_cell_count,
            target_cells=target_cells,
            cell_tolerance=cell_tolerance,
        )

    def _run_solve_cases_cluster(
        self,
        aoa_list,
        mesh_flag,
        base_dir,
        remote_base_dir,
        remote_sweep_dir,
        cr,
        cfg,
        mesh_settings,
        solver_settings,
        ref_area,
        ref_length,
    ):
        results = {}
        logger.info(f"\n--- [CLUSTER] Step 2: Running {len(aoa_list)} AoA Cases ---")

        for aoa in aoa_list:
            case_name = f"case_aoa_{aoa}"
            case_dir = os.path.join(self.base_work_dir, case_name)
            remote_case_dir = f"{remote_sweep_dir}/{case_name}"

            logger.info(f"  > [CLUSTER] Setting up {case_name}...")

            # Generate solver case locally (clones mesh from base_mesh)
            generator = CaseGenerator(base_dir, case_dir)
            generator.generate_case(
                aoa=aoa,
                velocity_mag=self.velocity_mag,
                mesh_settings=mesh_settings,
                solver_settings=solver_settings,
                ref_area=ref_area or self.ref_area,
                ref_length=ref_length or self.ref_length,
                n_cores=cfg.n_cores,
            )

            try:
                # Keep full solver output on the cluster; fetch only graph values.
                cr.generate_solve_slurm(case_dir, cfg.n_cores, aoa)
                success = cr.upload_case(case_dir, remote_case_dir)
                if success:
                    job_id = cr.submit_job(remote_case_dir, "solve.slurm")
                    success = bool(job_id) and cr.wait_for_job(
                        job_id, phase_name=f"solve_aoa{aoa:.0f}"
                    )

                if success:
                    import json
                    import shlex

                    extraction_script = """import json, os, sys
base = os.path.join(sys.argv[1], 'postProcessing', 'forceCoeffs')
times = sorted(name for name in os.listdir(base) if os.path.isdir(os.path.join(base, name)))
if not times:
    raise SystemExit('No forceCoeffs time directories found')
time_dir = os.path.join(base, times[-1])
data_file = next((os.path.join(time_dir, name) for name in ('coefficient.dat', 'forceCoeffs.dat') if os.path.isfile(os.path.join(time_dir, name))), None)
if data_file is None:
    raise SystemExit('No forceCoeffs data file found')
with open(data_file, encoding='utf-8') as stream:
    lines = [line.strip() for line in stream if line.strip()]
headers = [line for line in lines if line.startswith('#')]
header = next((line for line in reversed(headers) if 'time' in line.lower() and ('cd' in line.lower() or 'cl' in line.lower())), None)
columns = header.lstrip('#').split() if header else []
indices = {name.lower(): index for index, name in enumerate(columns)}
cd_index = indices.get('cd', 1)
cl_index = indices.get('cl', 2)
data = [line for line in lines if not line.startswith('#')]
if not data:
    raise SystemExit('No forceCoeffs values found')
parts = data[-1].replace('(', ' ').replace(')', ' ').split()
tail = data[-100:]
cl_values = []
cd_values = []
for line in tail:
    row = line.replace('(', ' ').replace(')', ' ').split()
    if len(row) > max(cl_index, cd_index):
        try:
            cl_values.append(float(row[cl_index]))
            cd_values.append(float(row[cd_index]))
        except (TypeError, ValueError):
            pass
converged = False
if len(cl_values) >= 2 and len(cd_values) >= 2:
    import statistics
    cl_avg = sum(cl_values) / len(cl_values)
    cd_avg = sum(cd_values) / len(cd_values)
    cl_std = statistics.stdev(cl_values)
    cd_std = statistics.stdev(cd_values)
    cl_relative = cl_std / abs(cl_avg) if abs(cl_avg) > 0.1 else cl_std
    converged = cl_relative < 0.005 and cd_std < 0.001
print(json.dumps({'cl': float(parts[cl_index]), 'cd': float(parts[cd_index]), 'converged': converged}))
"""
                    remote_command = (
                        f"python3 -c {shlex.quote(extraction_script)} "
                        f"{shlex.quote(remote_case_dir)}"
                    )
                    extracted = cr.run_remote(remote_command)
                    if extracted.returncode == 0:
                        try:
                            coeffs = json.loads(extracted.stdout.strip().splitlines()[-1])
                            results[aoa] = {
                                "cl": float(coeffs["cl"]),
                                "cd": float(coeffs["cd"]),
                                "converged": bool(coeffs.get("converged", False)),
                                "mesh_quality_flag": mesh_flag,
                            }
                            logger.info(
                                "    [CLUSTER] AoA %s: CL=%.4f, CD=%.4f, mesh_flag=%s",
                                aoa, results[aoa]["cl"], results[aoa]["cd"], mesh_flag,
                            )
                        except (IndexError, KeyError, ValueError, json.JSONDecodeError) as exc:
                            logger.warning("    [CLUSTER] AoA %s: Invalid coefficient summary: %s", aoa, exc)
                            results[aoa] = None
                    else:
                        logger.warning(
                            "    [CLUSTER] AoA %s: Coefficient extraction failed: %s",
                            aoa, extracted.stderr,
                        )
                        results[aoa] = None
                else:
                    logger.error("    [CLUSTER] AoA %s: SLURM job failed", aoa)
                    results[aoa] = None
            finally:
                import shutil
                shutil.rmtree(case_dir, ignore_errors=True)

        return results

    # ── Local Script Execution ───────────────────────────────────────────

    def _execute_bash_script(self, working_dir, script_name):
        """Executes a bash script in the specified directory via WSL."""
        try:
            cmd = ["wsl", "bash", script_name]
            process = subprocess.Popen(
                cmd, cwd=working_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            for line in process.stdout:
                print(line.strip(), flush=True)
            returncode = process.wait()
            print(f"DEBUG: Script '{script_name}' in {working_dir} finished with EXIT CODE {returncode}")
            return returncode == 0
        except Exception as e:
            print(f"EXCEPTION during {script_name} in {working_dir}: {e}")
            return False

    def _run_simulation(self, case_dir, wsl_env=True):
        """
        Runs the OpenFOAM commands.
        If wsl_env is True, uses 'wsl' prefix for commands.
        """

        # Standard OpenFOAM parallel workflow
        if self.n_cores > 1:
            script_content = f"""#!/bin/bash
source /opt/OpenFOAM/OpenFOAM-11/etc/bashrc || source /opt/openfoam11/etc/bashrc || source /usr/lib/openfoam/openfoam11/etc/bashrc || echo "Warning: OpenFOAM bashrc not found"

# Stop on error
set -e
set -o pipefail

echo "Running surfaceFeatures..."
surfaceFeatures | tee log.surfaceFeatures

echo "Running blockMesh..."
blockMesh | tee log.blockMesh

echo "Cleaning old processor directories..."
rm -rf processor*

echo "Decomposing for parallel run..."
decomposePar -copyZero -force | tee log.decomposePar

echo "Running snappyHexMesh in parallel ({self.n_cores} cores)..."
mpirun -np {self.n_cores} snappyHexMesh -parallel -overwrite | tee log.snappyHexMesh

echo "Running foamRun solver in parallel ({self.n_cores} cores)..."
mpirun -np {self.n_cores} foamRun -parallel | tee log.foamRun

echo "Reconstructing mesh and solution..."
reconstructParMesh -constant -mergeTol 1e-06 | tee log.reconstructParMesh
reconstructPar -latestTime | tee log.reconstructPar
"""
        else:
            script_content = """#!/bin/bash
source /opt/OpenFOAM/OpenFOAM-11/etc/bashrc || source /opt/openfoam11/etc/bashrc || source /usr/lib/openfoam/openfoam11/etc/bashrc || echo "Warning: OpenFOAM bashrc not found"

# Stop on error
set -e
set -o pipefail

# Run commands
echo "Running surfaceFeatures..."
surfaceFeatures | tee log.surfaceFeatures

echo "Running blockMesh..."
blockMesh | tee log.blockMesh

echo "Running snappyHexMesh..."
snappyHexMesh -overwrite | tee log.snappyHexMesh

echo "Running foamRun..."
foamRun | tee log.foamRun
"""
        script_path_win = os.path.join(case_dir, "run_openfoam.sh")
        # Write with LF line endings for Linux
        with open(script_path_win, "w", newline='\n') as f:
            f.write(script_content)

        try:
            # Execute via wsl bash for consistency
            cmd = ["wsl", "bash", "run_openfoam.sh"]

            print(f"Executing: {' '.join(cmd)} in {case_dir}")

            # Use Popen to capture and print output in real-time
            process = subprocess.Popen(
                cmd,
                cwd=case_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )

            # Read and print output as it arrives
            full_output = []
            while True:
                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                if line:
                    print(line.strip(), flush=True)
                    full_output.append(line)

            returncode = process.wait()

            if returncode != 0:
                print(f"Error running simulation (Exit Code {returncode})")
                return False

            return True

        except Exception as e:
            print(f"Exception during execution: {e}")
            import traceback
            traceback.print_exc()
            return False


def run_simulation(case_dir, solver='simpleFoam', parallel=True, n_processors=4):
    """
    Top-level wrapper for OpenFOAMRunner to match the integration signature.
    Note: Current implementation ignore 'parallel' and 'n_processors' as they 
    need to be implemented in the run_openfoam.sh script generation.
    """
    # Now we pass parallel settings to the runner
    runner = OpenFOAMRunner(base_work_dir=os.path.dirname(case_dir), stl_info=None, n_cores=n_processors if parallel else 1)
    return runner._run_simulation(case_dir)
