"""
multi_fidelity_campaign.py
==========================
Unified multi-fidelity Bayesian Optimization campaign.
Fuses XFLR5 (low-fi) and OpenFOAM (high-fi) via Co-Kriging.
"""

from __future__ import annotations

import os
import sys
import time
import shutil
import logging
from datetime import datetime
from pathlib import Path

# Add project root and modules to sys.path FIRST (before all project imports)
root_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root_dir)
sys.path.append(os.path.join(root_dir, 'modules'))

# ===========================================================================
# Logging Bootstrap — MUST be before any project module imports so that
# every sub-module's getLogger(__name__) inherits these handlers automatically.
# ===========================================================================
_log_dir = Path(root_dir) / "results" / "logs"
_log_dir.mkdir(parents=True, exist_ok=True)
_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
_log_file = _log_dir / f"campaign_master_{_timestamp}.log"

# Wipe any handlers that stdlib may have pre-installed
for _h in logging.root.handlers[:]:
    logging.root.removeHandler(_h)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler(_log_file, mode='a', encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)
logger.info("=" * 70)
logger.info(f"Campaign started.  Full log saved → {_log_file}")
logger.info("[BOOTSTRAP-CHECK] SUCCESS: Running the LATEST version with plot fixes.")
logger.info("=" * 70)

# ===========================================================================
# Now safe to import project modules — they will inherit the root handlers.
# ===========================================================================
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
import json

# Project module imports
from CFD_machine_learning import WingOptimizer, FIDELITY_LOW, FIDELITY_HIGH
from xflr5_integration.parametric_wing import ParametricWing, CSTAirfoil
from avl_integration.avl_runner import AVLRunner
from openfoam_runner.runner import OpenFOAMRunner
from parametric_CAD.geometry_validation import GeometryValidator
from lf_evaluator import LowFidelityEvaluator, XFoilConfig
from stall_detector import extract_clmax_from_polar

# ===========================================================================
# Configuration & Constants
# ===========================================================================
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__))) / "results" / "campaign_results"
TARGET_WING_AREA = 0.3 # m^2
MAX_SWEEP_TIGHT = 5.0
BO_STEP_FRACTION = 0.12  # max per-dimension move as fraction of bound width
BO_BLEND_ALPHA = 0.30    # move 30% toward acquisition candidate
FIXED_POLAR_ANGLES = [12.0, 14.0, 16.0, 18.0]

BASE_DIR.mkdir(parents=True, exist_ok=True)

# AVL Config
AVL_PATH = r"C:\Users\Uporabnik\Downloads\avl352.exe"
AVL_WORK_DIR = BASE_DIR / "avl_temp"

# OpenFOAM Config
OF_RUNS_DIR = Path(r"D:\Runs")
OF_CORES = 4
XFOIL_CONFIG = {
    "binary_path": r"C:\Users\Uporabnik\Downloads\XFOIL6.99\xfoil.exe",
    "reynolds": 500000,
    "aoa_start": -2.0,
    "aoa_stop": 20.0,
    "aoa_step": 0.5,
    "margin_deg": 1.0,
    "timeout_sec": 30,
}


def get_conservative_bounds(n_params: int) -> List[Tuple[float, float]]:
    """
    Returns BO-safe bounds that keep search in AVL-reliable regions.
    """
    base_bounds = GeometryValidator.constrained_parameter_bounds(n_params=n_params)
    bounds = [tuple(b) for b in base_bounds]

    if n_params == 29:
        # [semi_span, taper, sweep, dihedral, twist_tip, 24*CST]
        bounds[2] = (-MAX_SWEEP_TIGHT, MAX_SWEEP_TIGHT)

        # Tight CST bounds to reduce non-physical shapes
        for i in range(5, 11):   # root upper
            bounds[i] = (0.08, 0.30)
        for i in range(11, 17):  # root lower
            bounds[i] = (-0.30, -0.08)
        for i in range(17, 23):  # tip upper
            bounds[i] = (0.06, 0.25)
        for i in range(23, 29):  # tip lower
            bounds[i] = (-0.25, -0.06)
    elif n_params == 9:
        # [semi_span, taper, twist_tip, sweep, root_tc, root_mc, root_mcp, tip_tc, tip_mc]
        bounds[1] = (0.30, 0.70)   # taper
        bounds[2] = (-6.0, -1.5)   # twist_tip
        bounds[3] = (-8.0, 8.0)    # sweep
        bounds[4] = (0.10, 0.18)   # root_tc
        bounds[5] = (0.00, 0.06)   # root_mc
        bounds[6] = (0.25, 0.70)   # root_mcp
        bounds[7] = (0.08, 0.16)   # tip_tc
        bounds[8] = (0.00, 0.06)   # tip_mc

    return bounds


def _max_normalized_step(x_prev: np.ndarray, x_new: np.ndarray, param_bounds: List[Tuple[float, float]]) -> float:
    widths = np.array([b[1] - b[0] for b in param_bounds], dtype=float)
    widths = np.where(widths <= 1e-12, 1.0, widths)
    return float(np.max(np.abs((x_new - x_prev) / widths)))


def conservative_candidate(
    x_candidate: np.ndarray,
    param_bounds: List[Tuple[float, float]],
    x_anchor: Optional[np.ndarray] = None,
    blend_alpha: float = BO_BLEND_ALPHA,
    step_fraction: float = BO_STEP_FRACTION,
) -> np.ndarray:
    """
    Blend and clip candidate moves in normalized space for BO stability.
    """
    x = np.asarray(x_candidate, dtype=float).copy()
    low = np.array([b[0] for b in param_bounds], dtype=float)
    high = np.array([b[1] for b in param_bounds], dtype=float)
    widths = high - low

    x = np.clip(x, low, high)
    if x_anchor is None:
        return x

    anchor = np.asarray(x_anchor, dtype=float)
    blended = (1.0 - blend_alpha) * anchor + blend_alpha * x
    delta = blended - anchor
    max_step = step_fraction * widths
    clipped = anchor + np.clip(delta, -max_step, max_step)
    return np.clip(clipped, low, high)


def _extract_cst_blocks(x: np.ndarray) -> Optional[List[np.ndarray]]:
    if len(x) != 29:
        return None
    return [
        x[5:11],   # root upper
        x[11:17],  # root lower
        x[17:23],  # tip upper
        x[23:29],  # tip lower
    ]


def _cst_regularity_ok(x: np.ndarray, l2_limit: float = 0.85, roughness_limit: float = 0.60) -> bool:
    blocks = _extract_cst_blocks(x)
    if blocks is None:
        return True
    for coeff in blocks:
        l2 = float(np.linalg.norm(coeff))
        # Curvature proxy on coefficients (second finite difference)
        roughness = float(np.sum(np.abs(np.diff(coeff, n=2))))
        if l2 > l2_limit or roughness > roughness_limit:
            return False
    return True


def _airfoil_physical_ok(wing: ParametricWing) -> bool:
    validator = GeometryValidator()
    root_x, root_y = wing.airfoil_root.compute_coords(250)
    tip_x, tip_y = wing.airfoil_tip.compute_coords(250)
    root_ok, _ = validator.validate_airfoil(np.array(root_x), np.array(root_y))
    tip_ok, _ = validator.validate_airfoil(np.array(tip_x), np.array(tip_y))
    return bool(root_ok and tip_ok)


def is_physically_meaningful_design(
    x: np.ndarray,
    target_area: float,
    param_bounds: List[Tuple[float, float]],
    strict_airfoil: bool = True,
) -> bool:
    """
    Strict validity gate used by BO acquisition and evaluation retries.
    """
    try:
        # Bound check first
        low = np.array([b[0] for b in param_bounds], dtype=float)
        high = np.array([b[1] for b in param_bounds], dtype=float)
        if np.any(x < low) or np.any(x > high):
            return False

        wing = build_wing_from_vector(x, target_area=target_area)

        # Relaxed feasibility for 9-param NACA mode.
        if len(x) == 9:
            taper = float(x[1])
            twist = float(x[2])
            sweep = float(x[3])
            root_tc, root_mc, root_mcp, tip_tc, tip_mc = map(float, x[4:9])
            if not (0.28 <= taper <= 0.72):
                return False
            if not (-6.5 <= twist <= -1.0):
                return False
            if not (-10.0 <= sweep <= 10.0):
                return False
            if not (0.09 <= root_tc <= 0.20 and 0.07 <= tip_tc <= 0.18):
                return False
            if tip_tc > root_tc + 0.03:
                return False
            if not (0.0 <= root_mc <= 0.07 and 0.0 <= tip_mc <= 0.07):
                return False
            if not (0.20 <= root_mcp <= 0.75):
                return False
        else:
            v = GeometryValidator()
            is_planform_valid, _ = v.validate_wing_planform(wing)
            if not is_planform_valid:
                return False

        # Tight sweep consistency for all design vectors.
        if len(x) == 9:
            if abs(float(wing.sweep_LE)) > 10.0:
                return False
        elif abs(float(wing.sweep_LE)) > MAX_SWEEP_TIGHT:
            return False

        if not _cst_regularity_ok(x):
            return False
        if strict_airfoil and not _airfoil_physical_ok(wing):
            return False

        return True
    except Exception:
        return False


def is_relaxed_naca9_design(x: np.ndarray, target_area: float) -> bool:
    """
    Feasibility gate tuned for 9-parameter NACA mode.
    """
    try:
        if len(x) != 9:
            return False
        wing = build_wing_from_vector(x, target_area=target_area)
        taper = float(x[1])
        twist = float(x[2])
        sweep = float(x[3])
        root_tc, root_mc, root_mcp, tip_tc, tip_mc = map(float, x[4:9])

        if not (0.25 <= taper <= 0.75):
            return False
        if not (-7.0 <= twist <= -1.0):
            return False
        if not (-10.0 <= sweep <= 10.0):
            return False
        if not (0.08 <= root_tc <= 0.20 and 0.06 <= tip_tc <= 0.18):
            return False
        if tip_tc > root_tc + 0.05:
            return False
        if not (0.0 <= root_mc <= 0.08 and 0.0 <= tip_mc <= 0.08):
            return False
        if not (0.15 <= root_mcp <= 0.80):
            return False

        # Keep broad geometric sanity only.
        if wing.span <= wing.root_chord:
            return False
        ar = (wing.span ** 2) / target_area if target_area > 0 else 0.0
        if not (4.0 <= ar <= 16.0):
            return False
        return True
    except Exception:
        return False

# ===========================================================================
# Helper: Geometry Bridge (Parameters -> Wing -> CAD/CFD)
# ===========================================================================

def build_wing_from_vector(X: np.ndarray, n_cst: int = 6, target_area: float = 0.3) -> ParametricWing:
    """
    Reconstructs a ParametricWing from the optimization design vector.
    X = [semi_span, taper, sweep, dihedral, twist_tip, au_root(6), al_root(6), au_tip(6), al_tip(6)]
    Total = 5 + 6*4 = 29 parameters.
    """
    wing = ParametricWing()
    
    # Extract planform parameters
    semi_span  = float(X[0])
    taper      = float(X[1])
    span_full  = 2.0 * semi_span
    
    # 1. Planform Derivation (Fixed Area Mode)
    # Area = 0.5 * (c_root + c_tip) * span = 0.5 * c_root * (1 + taper) * span
    # c_root = (2 * target_area) / (span * (1 + taper))
    root_chord = (2.0 * target_area) / (span_full * (1.0 + taper))
    tip_chord  = root_chord * taper
    
    # Immediate area verification
    actual_area_check = 0.5 * (root_chord + tip_chord) * span_full
    assert abs(actual_area_check - target_area) < 1e-4, \
        f"Area mismatch in build_wing_from_vector: {actual_area_check:.4f} vs {target_area:.4f}"

    wing.span       = span_full
    wing.root_chord = root_chord
    wing.tip_chord  = tip_chord

    if len(X) == 29:
        wing.sweep_LE   = float(X[2])
        wing.dihedral   = float(X[3])
        wing.twist_tip  = float(X[4])
        
        # CST (24 params)
        idx = 5
        au_root = X[idx:idx+n_cst]; idx += n_cst
        al_root = X[idx:idx+n_cst]; idx += n_cst
        au_tip  = X[idx:idx+n_cst]; idx += n_cst
        al_tip  = X[idx:idx+n_cst]; idx += n_cst
        
        from xflr5_integration.parametric_wing import CSTAirfoil
        wing.airfoil_root = CSTAirfoil(au_root, al_root)
        wing.airfoil_tip  = CSTAirfoil(au_tip, al_tip)
    elif len(X) == 9:
        # NACA 4-digit (9 params total)
        # Vector: [semi_span, taper, twist, sweep, root_tc, root_mc, root_mcp, tip_tc, tip_mc]
        from xflr5_integration.parametric_wing import NACA4Airfoil
        
        # Extract NACA params
        root_tc = float(X[4])
        root_mc = float(X[5])
        root_p  = float(X[6])
        tip_tc  = float(X[7])
        tip_mc  = float(X[8])
        tip_p   = root_p # Tie tip position to root to save a dimension
        
        wing.airfoil_root = NACA4Airfoil(m=root_mc, p=root_p, t=root_tc)
        wing.airfoil_tip  = NACA4Airfoil(m=tip_mc, p=tip_p, t=tip_tc)
        
        # Override planform for specific n=9 mapping
        wing.dihedral = 3.0 # Fixed as per discussion
        wing.sweep_LE = float(X[3])
        wing.twist_tip = float(X[2])
    
    # Sanity checks
    assert wing.span > wing.root_chord, f"Span ({wing.span:.2f}) < Root Chord ({wing.root_chord:.2f}); likely swapped."
    ar = (wing.span**2) / target_area if target_area > 0 else 1.0
    assert 4.0 < ar < 15.0, f"Unrealistic Aspect Ratio: {ar:.2f}"
    
    return wing

def wing_to_stl(wing: ParametricWing, stl_path: Path, target_area: float = TARGET_WING_AREA):
    """
    Exports the wing to STL using OpenVSP isolated in a Python 3.10 subprocess.
    """
    import tempfile
    import json
    import subprocess
    import os
    
    logger.info(f"Exporting wing to STL via OpenVSP: {stl_path}")
    
    step_path = str(stl_path).replace(".stl", ".step")
    
    # Extract root and tip airfoils
    root_x, root_y = wing.airfoil_root.compute_coords(200)
    tip_x, tip_y = wing.airfoil_tip.compute_coords(200)
    
    # Use actual wing area for logging/reference
    actual_area = wing.span * (wing.root_chord + wing.tip_chord) / 2.0
    logger.info(
        f"STL export planform: full_span={wing.span:.4f} m, semi={wing.span/2.0:.4f} m, "
        f"c_root={wing.root_chord:.4f} m, c_tip={wing.tip_chord:.4f} m "
        f"(actual area {actual_area:.4f} m^2 | Target {target_area:.4f} m^2)"
    )
    
    semi = float(wing.span) * 0.5
    params = {
        'span': float(wing.span),
        'semi_span': semi,
        'root_chord': float(wing.root_chord),
        'tip_chord': float(wing.tip_chord),
        'sweep_LE': float(wing.sweep_LE),
        'dihedral': float(wing.dihedral),
        'root_x': root_x.tolist(),
        'root_y': root_y.tolist(),
        'tip_x': tip_x.tolist(),
        'tip_y': tip_y.tolist(),
        'stl_path': str(stl_path),
        'step_path': step_path
    }
    
    # Dump to temp JSON
    fd, json_path = tempfile.mkstemp(suffix='.json')
    with os.fdopen(fd, 'w') as f:
        json.dump(params, f)
        
    vsp_exporter_script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'modules',
        'openvsp_export',
        'vsp_exporter.py'
    )
    
    try:
        # OpenVSP 3.47.0 _vsp.pyd requires Python 3.13
        res = subprocess.run(['py', '-3.13', vsp_exporter_script, json_path], capture_output=True, text=True)
        if res.returncode != 0:
            logger.error(f"OpenVSP Export Failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            return False
        
        # Parse JSON output from the exporter
        try:
            # The exporter might have printed other things, so we find the last line that looks like JSON
            json_out = None
            for line in reversed(res.stdout.splitlines()):
                if line.strip().startswith('{') and line.strip().endswith('}'):
                    json_out = json.loads(line)
                    break
            
            if json_out and json_out.get('success'):
                # We expect "surface" and "root" keys
                surface_path = json_out.get('surface')
                root_path = json_out.get('root')
                
                if surface_path and os.path.exists(surface_path) and root_path and os.path.exists(root_path):
                    logger.info(f"STL Split Success: Surface={os.path.basename(surface_path)}, Root={os.path.basename(root_path)}")
                    # We store these in a way that CaseGenerator can find them.
                    # For now, we'll return a dict or stick to the stl_path naming convention.
                    # We'll use the stl_path as the base name.
                    return {
                        "surface": surface_path,
                        "root": root_path,
                        "addLayers": True
                    }
                else:
                    logger.warning("STL Split produced missing files. Falling back to single STL.")
            else:
                logger.warning("vsp_exporter.py did not report success in JSON. Falling back.")
        except Exception as json_err:
            logger.warning(f"Failed to parse vsp_exporter JSON output: {json_err}. Falling back to single STL path.")

        # Fallback: check if the original stl_path exists
        if os.path.exists(stl_path):
            logger.info("Falling back to single-STL mode (addLayers=False)")
            return {
                "surface": str(stl_path),
                "root": None,
                "addLayers": False
            }
        
        logger.error(f"OpenVSP Exporter completed but no STL files found at {stl_path} or via JSON.")
        return False
    except Exception as e:
        logger.error(f"Exception running OpenVSP exporter: {e}")
        return False
    finally:
        if os.path.exists(json_path):
            try:
                os.remove(json_path)
            except:
                pass

# ===========================================================================
# Stall Detection Helpers
# ===========================================================================
# (Replaced by extract_clmax_from_polar in stall_detector.py)
# FIXED_POLAR_ANGLES is defined at module level above (currently [12.0, 14.0, 16.0, 18.0])

from stall_detector import extract_clmax_from_polar

# ===========================================================================
# Evaluation Wrapper
# ===========================================================================

class MultiFidelityEvaluator:
    def __init__(self, of_runs_dir: Optional[Path] = None, n_cores: int = 4, 
                 mesh_settings: Optional[dict] = None, solver_settings: Optional[dict] = None,
                 target_area: float = 0.3, xfoil_config: Optional[dict] = None):
        self.low_fi_runner = AVLRunner(avl_path=AVL_PATH, work_dir=str(AVL_WORK_DIR))
        self.xfoil_config = XFoilConfig(**xfoil_config) if isinstance(xfoil_config, dict) else XFoilConfig()
        self.lf_evaluator = LowFidelityEvaluator(self.low_fi_runner, self.xfoil_config)
        self.of_runs_dir = of_runs_dir or OF_RUNS_DIR
        self.n_cores = n_cores
        self.mesh_settings = mesh_settings
        self.solver_settings = solver_settings
        self.target_area = target_area
        
        # Bias correction state (Legacy, unused but kept for compatibility)
        self.alpha_correction = 3.0
        self.recorded_offsets = []

    def run_fixed_polar_cfd(self, wing, actual_area, angles=None):
        """
        Runs a rigid 4-point OpenFOAM polar and returns the raw results mapping.
        Replaces adaptive extension logic with simple robust mapping.
        """
        if angles is None:
            angles = FIXED_POLAR_ANGLES
            
        iteration_id = str(int(time.time()))[-6:]
        work_dir = self.of_runs_dir / f"bo_iter_{iteration_id}"
        work_dir.mkdir(parents=True, exist_ok=True)
        
        temp_stl = work_dir / "wing.stl"
        stl_info = wing_to_stl(wing, temp_stl, target_area=self.target_area)
        if not stl_info:
            logger.error("  Geometry generation failed.")
            return None
        
        of_ref_area = actual_area / 2.0
        logger.info(f"  Syncing OpenFOAM Reference: Aref={of_ref_area:.4f} m^2 (Half of {actual_area:.4f} m^2)")
        
        of_runner = OpenFOAMRunner(
            base_work_dir=str(work_dir),
            stl_info=stl_info,
            n_cores=self.n_cores,
            ref_area=of_ref_area
        )
        
        logger.info(f"  Executing Fixed Polar CFD at angles: {angles}")
        batch_results = of_runner.run_sweep(
            aoa_list=angles,
            mesh_settings=self.mesh_settings,
            solver_settings=self.solver_settings
        )
        
        # Log the full polar for transparency
        if batch_results:
            for a, r in batch_results.items():
                if r:
                    logger.info(f"    POLAR POINT [AoA {a}]: CL={r.get('cl','N/A'):.4f}, CD={r.get('cd','N/A'):.4f}")
                else:
                    logger.warning(f"    POLAR POINT [AoA {a}]: OpenFOAM FAILED")
        return batch_results

    def evaluate(self, X: np.ndarray, fidelity: int) -> Dict[str, Any]:
        logger.info(f"Evaluator entry: fidelity={fidelity}, design_vector={X.tolist()}")
        wing = build_wing_from_vector(X, target_area=self.target_area)
        n_params = len(X)
        
        # Validation gate:
        # - strict validator for CST/29D
        # - relaxed NACA-specific gate for 9D mode
        if n_params == 9:
            logger.info("Validation mode: relaxed 9-parameter NACA gate")
            if not is_relaxed_naca9_design(np.asarray(X, dtype=float), self.target_area):
                logger.warning("Rejecting invalid 9-param geometry (relaxed gate failed).")
                return None
        else:
            validator = GeometryValidator()
            is_valid, msg = validator.validate_wing_planform(wing)
            if not is_valid:
                logger.warning(f"Rejecting invalid geometry: {msg}")
                return None
        
        # Calculate actual area for solver consistency
        actual_area = (wing.root_chord + wing.tip_chord) * wing.span / 2.0
        
        if fidelity == FIDELITY_LOW:
            # Coupled XFoil+AVL is valid only for 9-param NACA designs.
            if n_params == 9:
                logger.info("--- Running Coupled LF (XFoil + AVL) ---")
                lf_res = self.lf_evaluator.evaluate(wing)
                if lf_res is None:
                    return None

                clmax_lf = max(0.5, min(2.5, float(lf_res.CL))) if lf_res.CL is not None else None
                ld_lf = float(lf_res.CL_CD) if lf_res.CL_CD is not None else None
                cd_lf = float(lf_res.CD) if lf_res.CD is not None else None
                results = {
                    "CLmax": clmax_lf,
                    "L_D_max": ld_lf,
                    "alpha_stall": float(lf_res.stall_aoa),
                    "alpha_stall_avl": float(lf_res.stall_aoa),
                    "avl_monotonic": bool(lf_res.unconverged),
                    "CL0": 0.0,
                    "Cm_cruise": 0.0,
                    "CD": cd_lf,
                    "stall_detected": bool(lf_res.stall_detected),
                    "unconverged": bool(lf_res.unconverged),
                    "actual_area": actual_area,
                    "polar": lf_res.avl_polar,
                }
                logger.info(
                    "  LF Results: CL=%s CD=%s CL/CD=%s StallAoA=%.2f Detected=%s (Area=%.4f)",
                    f"{lf_res.CL:.3f}" if lf_res.CL is not None else "None", 
                    f"{lf_res.CD:.4f}" if lf_res.CD is not None else "None", 
                    f"{lf_res.CL_CD:.2f}" if lf_res.CL_CD is not None else "None", 
                    lf_res.stall_aoa, lf_res.stall_detected, actual_area
                )
                return results

            # For CST / 29D mode, keep legacy AVL-only low-fi.
            logger.info("--- Running AVL (Low Fidelity, CST mode) ---")
            results = self.low_fi_runner.analyze(wing, v_inf=20.0, alpha_start=0.0, alpha_end=20.0, alpha_step=1.0)
            if results and 'polar' in results:
                alpha_stall, is_fallback = estimate_stall_aoa_avl(results['polar'])
                results['alpha_stall_avl'] = alpha_stall
                results['avl_monotonic'] = is_fallback
                results['CLmax'] = max(0.5, min(2.5, results['CLmax']))
                results['actual_area'] = actual_area
                results['stall_detected'] = not is_fallback
                results['unconverged'] = bool(is_fallback)
                results['CD'] = 0.0
            return results
        
        else: # HIGH FIDELITY
            logger.info("--- Running Fixed Polar OpenFOAM (High Fidelity) ---")
            
            # Step 1: Run the fixed 4-point polar
            polar_results = self.run_fixed_polar_cfd(wing, actual_area, FIXED_POLAR_ANGLES)
            
            if not polar_results:
                logger.error("  OpenFOAM Sweep completely failed (no results dictionary returned).")
                return None
                
            # Step 2: Extract peak via polynomial fit
            cl_max, alpha_stall_cfd, ld_max = extract_clmax_from_polar(polar_results)
            
            if cl_max is None:
                logger.error("  Insufficient valid CFD points for peak extraction. Aborting evaluation.")
                return None
                
            logger.info(f"  Surrogate Extraction Success: CLmax={cl_max:.3f} at AoA={alpha_stall_cfd:.2f} deg, Max L/D={ld_max:.2f}")

            # Obtain baseline CL for logging (e.g., at lowest angle simulated)
            cl0 = 0.0
            sorted_angles = sorted([a for a, res in polar_results.items() if res is not None])
            if sorted_angles:
                cl0 = polar_results[sorted_angles[0]].get('cl', 0.0)

            return {
                "CLmax": float(cl_max),
                "L_D_max": float(ld_max),
                "alpha_stall": float(alpha_stall_cfd),
                "alpha_stall_avl": 15.0,  # Legacy UI placeholder
                "CL0": float(cl0),
                "Cm_cruise": 0.0,
            }

# ===========================================================================
# Robust Evaluation with Tweaking
# ===========================================================================

def evaluate_with_tweaks(evaluator, x_raw, param_bounds, fidelity, max_retries=5):
    """
    Attempts to evaluate a wing, and if it fails validation, applies small
    perturbations (tweaks) to bring it into the valid design space.
    """
    x = x_raw.copy()
    n_params = len(x_raw)
    
    prescreen_fail_count = 0
    for attempt in range(max_retries):
        x = GeometryValidator.repair_parameter_vector(x, param_bounds)
        # For 9-param low-fi, treat airfoil checks as advisory to avoid dead-looping DOE.
        strict_airfoil = False if (fidelity == FIDELITY_LOW and n_params == 9) else (fidelity == FIDELITY_LOW and n_params == 9)
        if n_params == 9:
            design_ok = is_relaxed_naca9_design(np.asarray(x, dtype=float), evaluator.target_area)
        else:
            design_ok = is_physically_meaningful_design(
                x, evaluator.target_area, param_bounds, strict_airfoil=strict_airfoil
            )
        if not design_ok:
            prescreen_fail_count += 1
            if attempt == max_retries - 1:
                logger.info(
                    "  Pre-screen failed %d/%d attempts (strict_airfoil=%s). Trying final guarded evaluation.",
                    prescreen_fail_count, max_retries, strict_airfoil
                )
            if attempt < max_retries - 1:
                for i in range(len(x)):
                    low, high = param_bounds[i]
                    noise = np.random.normal(0, 0.01 * (high - low))
                    x[i] = np.clip(x[i] + noise, low, high)
                # For 9-param low-fi, do not block evaluation even when pre-screen says no.
                if not (fidelity == FIDELITY_LOW and n_params == 9):
                    continue
            # Last attempt: for high-fi, try one guarded evaluation anyway.
            if fidelity != FIDELITY_LOW:
                res_last = evaluator.evaluate(x, fidelity)
                if res_last is not None:
                    logger.info("  Salvaged high-fi design despite pre-screen failure.")
                    return x, res_last
            # In low-fi 9-param mode, allow evaluator to decide.
            if fidelity == FIDELITY_LOW and n_params == 9:
                res_last = evaluator.evaluate(x, fidelity)
                if res_last is not None:
                    return x, res_last
            return None, None
        res = evaluator.evaluate(x, fidelity)
        if res is not None:
            if attempt > 0:
                logger.info(f"  Successfully salvaged design on attempt {attempt+1}")
            return x, res
            
        if attempt < max_retries - 1:
            logger.info(f"  Attempt {attempt+1} failed validation, tweaking...")
            for i in range(len(x)):
                low, high = param_bounds[i]
                noise = np.random.normal(0, 0.01 * (high - low))
                x[i] = np.clip(x[i] + noise, low, high)
                
    return None, None

# ===========================================================================
# Sensitivity Analysis Plotting
# ===========================================================================

def plot_sensitivity_analysis(optimizer, baseline_x, param_bounds, param_names, save_path):
    """
    Generates a 3x3 grid of plots showing how each parameter affects CLmax and L/D.
    Saves the figure to disk. Errors are caught and logged - never silent.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"[PLOT] Generating sensitivity dashboard → {save_path}")
    
    try:
        n_params = len(baseline_x)
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle("Wing Parameter Performance Impact (Surrogate Prediction)", 
                     fontsize=16, fontweight='bold', y=1.01)
        axes = axes.flatten()
        n_points = 40
        
        for i in range(n_params):
            ax = axes[i]
            p_name = param_names[i]
            p_low, p_high = param_bounds[i]
            sweep_values = np.linspace(p_low, p_high, n_points)
            X_sweep = np.tile(baseline_x, (n_points, 1))
            X_sweep[:, i] = sweep_values

            try:
                preds = optimizer.predict(X_sweep)
                cl_mean = preds['CLmax']['mean']
                cl_std  = preds['CLmax']['std']
                ld_mean = preds['L_D_max']['mean']
                ld_std  = preds['L_D_max']['std']
            except Exception as pred_err:
                logger.warning(f"[PLOT] Surrogate predict failed for param '{p_name}': {pred_err}")
                ax.set_title(f"{p_name}\n(no data yet)", fontsize=10, color='gray')
                ax.axis('off')
                continue

            # Left axis: CLmax
            color_cl = '#1f77b4'
            ax.set_title(f"Impact of {p_name}", fontweight='bold', fontsize=11)
            ax.set_xlabel(f"{p_name}")
            line1 = ax.plot(sweep_values, cl_mean, color=color_cl, label='CLmax', linewidth=2)
            ax.fill_between(sweep_values, cl_mean - cl_std, cl_mean + cl_std, color=color_cl, alpha=0.15)
            ax.set_ylabel('Max CL', color=color_cl)
            ax.tick_params(axis='y', labelcolor=color_cl)

            # Right axis: L/D
            ax2 = ax.twinx()
            color_ld = '#d62728'
            line2 = ax2.plot(sweep_values, ld_mean, color=color_ld, linestyle='--', label='L/D max', linewidth=2)
            ax2.fill_between(sweep_values, ld_mean - ld_std, ld_mean + ld_std, color=color_ld, alpha=0.1)
            ax2.set_ylabel('Max L/D', color=color_ld)
            ax2.tick_params(axis='y', labelcolor=color_ld)
            ax.grid(True, alpha=0.25)

            # Combined legend
            lns = line1 + line2
            labs = [l.get_label() for l in lns]
            ax.legend(lns, labs, loc='best', fontsize='small')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"[PLOT] ✓ Sensitivity dashboard saved → {save_path}")
        print(f"[PLOT] ✓ Graph saved: {save_path}", flush=True)

    except Exception as e:
        logger.error(f"[PLOT] ✗ plot_sensitivity_analysis FAILED: {e}", exc_info=True)
        print(f"[PLOT] ✗ Graph FAILED: {e}", flush=True)
        try:
            plt.close('all')
        except Exception:
            pass


def run_optimization(n_low=10, n_iter=5, target_area=0.3):
    n_params = 9
    param_bounds = get_conservative_bounds(n_params=n_params)
    param_names = [
        'semi_span', 'taper', 'twist_tip', 'sweep', 
        'root_tc', 'root_mc', 'root_mcp', 'tip_tc', 'tip_mc'
    ]

    optimizer = WingOptimizer(param_bounds, param_names)
    evaluator = MultiFidelityEvaluator(target_area=target_area, xfoil_config=XFOIL_CONFIG)
    campaign_rows: List[Dict[str, Any]] = []

    logger.info(f"=== Starting DOE (Low-Fidelity, n={n_low}) ===")
    count = 0
    X_low = []
    while count < n_low:
        x_raw = np.random.uniform([b[0] for b in param_bounds], [b[1] for b in param_bounds], n_params)
        x_final, res = evaluate_with_tweaks(evaluator, x_raw, param_bounds, FIDELITY_LOW)
        if res:
            metrics_dict = {m: np.array([res[m]]) for m in optimizer.metrics if res.get(m) is not None}
            if metrics_dict:
                optimizer.add_observations(x_final.reshape(1, -1), metrics_dict, fidelity=FIDELITY_LOW)
            X_low.append(x_final)
            campaign_rows.append(
                {
                    "stage": "low_fidelity",
                    "CL": float(res.get("CLmax", 0.0)) if res.get("CLmax") is not None else 0.0,
                    "CD": float(res.get("CD", 0.0)) if res.get("CD") is not None else 0.0,
                    "CL_CD": float(res.get("L_D_max", 0.0)) if res.get("L_D_max") is not None else 0.0,
                    "stall_aoa": float(res.get("alpha_stall", 0.0)),
                    "stall_detected": bool(res.get("stall_detected", False)),
                }
            )
            count += 1
            
            # Immediately update progress plot during DOE
            if count >= 2:
                logger.info(f"[PLOT-TRIGGER] Attempting plot for sample {count}/{n_low}")
                plot_sensitivity_analysis(
                    optimizer, 
                    x_final, 
                    param_bounds, 
                    param_names, 
                    BASE_DIR / "parameter_sensitivity_dashboard.png"
                )
                logger.info(f"  Updated sensitivity dashboard (DOE progress: {count}/{n_low})")
        else:
            logger.warning("  Could not salvage sample after multiple tweaks, retrying with new seed.")
    
    # Generate initial sensitivity plot after DOE
    if len(optimizer._observations) > 0:
        logger.info("Generating initial parameter sensitivity dashboard...")
        plot_sensitivity_analysis(
            optimizer, 
            optimizer._observations[0].X, 
            param_bounds, 
            param_names, 
            BASE_DIR / "parameter_sensitivity_dashboard.png"
        )

    logger.info("=== Starting High-Fi Seed (Best Low-Fi) ===")
    if len(optimizer._observations) > 0:
        cl_low = [obs.y['CLmax'] for obs in optimizer._observations if obs.fidelity == FIDELITY_LOW]
        if cl_low:
            best_idx = np.argmax(cl_low)
            x_high = X_low[best_idx]
            res_h = evaluator.evaluate(x_high, FIDELITY_HIGH)
            if res_h:
                metrics_dict = {m: np.array([res_h[m]]) for m in optimizer.metrics if res_h.get(m) is not None}
                if metrics_dict:
                    optimizer.add_observations(x_high.reshape(1, -1), metrics_dict, fidelity=FIDELITY_HIGH)
                campaign_rows.append(
                    {
                        "stage": "high_fidelity_seed",
                        "CL": float(res_h.get("CLmax", 0.0)) if res_h.get("CLmax") is not None else 0.0,
                        "CD": 0.0,
                        "CL_CD": float(res_h.get("L_D_max", 0.0)) if res_h.get("L_D_max") is not None else 0.0,
                        "stall_aoa": float(res_h.get("alpha_stall", 0.0)),
                        "stall_detected": True,
                    }
                )

    logger.info(f"=== Starting Bayesian Optimization Loop (iters={n_iter}) ===")
    for i in range(n_iter):
        logger.info(f"BO Iteration {i+1}/{n_iter}")
        def is_design_valid(x: np.ndarray) -> bool:
            if len(x) == 9:
                return is_relaxed_naca9_design(x, target_area=target_area)
            return is_physically_meaningful_design(x, target_area=target_area, param_bounds=param_bounds)

        # Use PI (more exploitative than EI) and clip normalized step size.
        next_x_raw = optimizer.suggest_next_sample(method="PI", constraint_callback=is_design_valid)
        high_fi_obs = [obs for obs in optimizer._observations if obs.fidelity == FIDELITY_HIGH]
        if high_fi_obs:
            incumbent_x = high_fi_obs[-1].X
            next_x_raw = conservative_candidate(next_x_raw, param_bounds, x_anchor=incumbent_x)
            logger.info(
                "  BO candidate stabilization: max normalized move %.3f",
                _max_normalized_step(incumbent_x, next_x_raw, param_bounds)
            )
        x_final, res = evaluate_with_tweaks(evaluator, next_x_raw, param_bounds, FIDELITY_HIGH)
        if res:
            metrics_dict = {m: np.array([res[m]]) for m in optimizer.metrics if res.get(m) is not None}
            if metrics_dict:
                optimizer.add_observations(x_final.reshape(1, -1), metrics_dict, fidelity=FIDELITY_HIGH)
            logger.info("  BO %d/%d high-fi complete: CLmax=%.3f L_D_max=%.2f", i + 1, n_iter, res.get("CLmax", 0), res.get("L_D_max", 0))
            campaign_rows.append(
                {
                    "stage": f"high_fidelity_bo_{i+1}",
                    "CL": float(res.get("CLmax", 0.0)) if res.get("CLmax") is not None else 0.0,
                    "CD": 0.0,
                    "CL_CD": float(res.get("L_D_max", 0.0)) if res.get("L_D_max") is not None else 0.0,
                    "stall_aoa": float(res.get("alpha_stall", 0.0)),
                    "stall_detected": True,
                }
            )
        else:
            logger.warning("  BO %d/%d: high-fi evaluation returned no result.", i + 1, n_iter)
        
        optimizer.plot_pareto_front(show=False, save_path=str(BASE_DIR / f"pareto_iter_{i}.png"))
        
        # Update sensitivity plot after each high-fidelity run
        hi_fi_so_far = [obs for obs in optimizer._observations if obs.fidelity == FIDELITY_HIGH]
        if hi_fi_so_far:
            best_x = hi_fi_so_far[-1].X
            plot_sensitivity_analysis(
                optimizer, 
                best_x, 
                param_bounds, 
                param_names, 
                BASE_DIR / "parameter_sensitivity_dashboard.png"
            )
            logger.info(f"  Updated sensitivity dashboard (Iter {i+1})")

    # ===========================================================================
    # Final Post-Processing: Save Champions
    # ===========================================================================
    logger.info("=== Campaign Complete: Identifying Champions ===")
    
    hi_fi_obs = [obs for obs in optimizer._observations if obs.fidelity == FIDELITY_HIGH]
    if not hi_fi_obs:
        logger.warning("No high-fidelity results to save.")
        return

    # Find Best L/D
    best_ld_obs = max(hi_fi_obs, key=lambda o: o.y.get('L_D_max', 0))
    # Find Best CLmax
    best_cl_obs = max(hi_fi_obs, key=lambda o: o.y.get('CLmax', 0))

    champions = {
        "best_efficiency_ld": best_ld_obs,
        "best_lift_clmax": best_cl_obs
    }

    for name, obs in champions.items():
        logger.info(f"Saving {name}... (Score: {obs.y.get('L_D_max' if 'efficiency' in name else 'CLmax'):.3f})")
        
        # 1. Save STL
        wing = build_wing_from_vector(obs.X, target_area=target_area)
        stl_path = BASE_DIR / f"{name}_wing.stl"
        stl_info = wing_to_stl(wing, stl_path, target_area=target_area)
        
        # 2. Save Parameters to JSON
        json_path = BASE_DIR / f"{name}_params.json"
        metadata = {
            "name": name,
            "performance": obs.y,
            "design_vector": obs.X.tolist(),
            "param_names": param_names,
            "fidelity": "High-Fidelity (OpenFOAM)"
        }
        with open(json_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        
        logger.info(f"  Exported STL to {stl_path.name}")
        logger.info(f"  Saved metadata to {json_path.name}")

    # 3. Sensitivity Analysis (Baseline is the best L/D design)
    sensitivity_path = BASE_DIR / "parameter_sensitivity_dashboard.png"
    plot_sensitivity_analysis(
        optimizer, 
        best_ld_obs.X, 
        param_bounds, 
        param_names, 
        sensitivity_path
    )

    logger.info("Optimization Campaign Demo Complete!")
    if campaign_rows:
        df_campaign = pd.DataFrame(campaign_rows)
        out_csv = BASE_DIR / "campaign_metrics_with_stall.csv"
        df_campaign.to_csv(out_csv, index=False)
        logger.info("Saved campaign metrics with stall AoA to %s", out_csv)

if __name__ == "__main__":
    run_optimization(n_low=10, n_iter=5)
