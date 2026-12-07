"""
synthetic_benchmark.py
======================
Synthetic multi-fidelity benchmark functions and adapter for testing Bayesian
Optimization (BO) and Kennedy-O'Hagan AR1 Co-Kriging in isolation from real CFD
solvers (AVL, XFoil, OpenFOAM).

Benchmark Functions Provided:
-----------------------------
1. Forrester 1D Pair (Forrester et al., 2007/2008):
   - HF: f_hf(x) = (6x - 2)^2 * sin(12x - 4),  x in [0, 1]
   - LF: f_lf(x) = 0.5 * f_hf(x) + 10*(x - 0.5) - 5
   - Relation: f_hf(x) = 2.0 * f_lf(x) - 20*(x - 0.5) + 10  (rho=2.0, linear delta)
   - Known Global Minimum: x* = 0.75724876, f(x*) = -6.02074006
   - Known Global Maximum: x* = 1.0, f(x*) = 15.82973195

2. Multi-Fidelity Branin 2D Pair (Dong et al., 2015):
   - HF: f_hf(x1, x2) = f_base(x1, x2) - 22.5 * x2,  x1 in [-5, 10], x2 in [0, 15]
   - LF: f_lf(x1, x2) = f_base(0.7*x1, 0.7*x2) - 15.75*x2 + 20*(x1 + 0.9)^2 - 50
   - Known Global Minimum: x* = [-3.78608872, 15.0], f(x*) = -333.91603435

Solver Adapter:
---------------
`SyntheticSolverAdapter` provides a drop-in replacement for:
- `MultiFidelityEvaluator` (multi_fidelity_campaign.py)
- `LowFidelityEvaluator` (lf_evaluator.py)
- `OpenFOAMRunner` (modules/openfoam_runner/runner.py)
- `AVLRunner` (modules/avl_integration/avl_runner.py)

Flagged Pipeline / Co-Kriging Issues Noticed During Inspection:
---------------------------------------------------------------
1. [ISSUE-RHO-VARIANCE-NEGLECT] In `CFD_machine_learning.py` (`CoKrigingSurrogate.fit()`):
   Candidate rho residuals `residuals_cand = y_high - rho_cand * mu_low_orig` are
   rescaled using `StandardScaler().fit_transform(residuals_cand)` before calling
   `gp_temp.log_marginal_likelihood()`. Because StandardScaler normalizes residuals to unit
   variance for EVERY candidate rho, the log-likelihood evaluates only the correlation structure
   and completely ignores the residual scale Jacobian term (-n * log(sigma_res)). As a result,
   the LML fails to penalize values of rho that produce large residual variance, skewing the
   fitted rho toward candidates with smooth normalized residuals regardless of actual scale.
2. [ISSUE-RHO-SATURATION-FALSE-ALARM] In `CFD_machine_learning.py`:
   The saturation warning `(self.rho - lo) / rho_range < 0.05` checks linear proximity to the
   lower bound of the wide grid [0.01, 50.0]. 5% of 49.99 is ~2.50. Thus, any fitted rho < 2.51
   (including rho=1.0, 1.3, 1.8, 2.0) triggers a false "rho is near grid boundary" warning
   even though rho is in the central physical range. A log-space bound check should be used instead.
3. [ISSUE-SHAPE-COUPLING-IN-TWEAKS] In `multi_fidelity_campaign.py`:
   `evaluate_with_tweaks()` and `run_iteration()` assume a 9D or 29D wing vector and invoke
   `build_wing_from_vector(x)`. Arbitrary N-D synthetic benchmarks bypass this by using
   `SyntheticSolverAdapter.evaluate()` directly without geometry mesh generation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# Global configuration flag for synthetic solver activation
USE_SYNTHETIC_SOLVER: bool = True

# Fidelity constants matching CFD_machine_learning
FIDELITY_LOW: int = 0
FIDELITY_HIGH: int = 1


# ===========================================================================
# 1. Noise Generator Helper
# ===========================================================================

def apply_noise(
    y: Union[float, np.ndarray],
    noise_type: Optional[str] = None,
    noise_level: float = 0.0,
    rng: Optional[np.random.RandomState] = None,
) -> Union[float, np.ndarray]:
    """
    Applies configurable additive or multiplicative noise to an evaluation output.

    Parameters
    ----------
    y : float or np.ndarray
        Clean function output.
    noise_type : Optional[str]
        'additive': y + N(0, noise_level^2)
        'multiplicative': y * (1 + N(0, noise_level^2))
        None: no noise (deterministic evaluation)
    noise_level : float
        Standard deviation of Gaussian noise. Default 0.0 (off).
    rng : Optional[np.random.RandomState]
        Optional random number generator for reproducible noise.
    """
    if noise_type is None or noise_level <= 0.0:
        return y

    gen = rng if rng is not None else np.random
    is_scalar = np.isscalar(y)
    y_arr = np.asarray(y, dtype=float)

    if noise_type.lower() == "additive":
        noise = gen.normal(loc=0.0, scale=noise_level, size=y_arr.shape)
        res = y_arr + noise
    elif noise_type.lower() == "multiplicative":
        noise = gen.normal(loc=0.0, scale=noise_level, size=y_arr.shape)
        res = y_arr * (1.0 + noise)
    else:
        raise ValueError(
            f"Unsupported noise_type '{noise_type}'. Supported: None, 'additive', 'multiplicative'."
        )

    return float(res) if is_scalar else res


# ===========================================================================
# 2. Forrester Multi-Fidelity Functions (1D)
# ===========================================================================

# Closed-form analytical optima metadata for Forrester
FORRESTER_DOMAIN: Tuple[float, float] = (0.0, 1.0)
FORRESTER_BOUNDS: List[Tuple[float, float]] = [(0.0, 1.0)]

FORRESTER_GLOBAL_MIN_X: np.ndarray = np.array([0.757248757841856])
FORRESTER_GLOBAL_MIN_Y: float = -6.020740055767056

FORRESTER_GLOBAL_MAX_X: np.ndarray = np.array([1.0])
FORRESTER_GLOBAL_MAX_Y: float = 15.829731945974109

# AR1 Relationship Parameters: f_hf(x) = rho * f_lf(x) + delta(x)
# f_lf(x) = 0.5 * f_hf(x) + 10*(x - 0.5) - 5
# -> f_hf(x) = 2.0 * f_lf(x) - 20*(x - 0.5) + 10
FORRESTER_RHO_TRUE: float = 2.0


def forrester_hf(
    x: Union[float, List[float], np.ndarray],
    noise_type: Optional[str] = None,
    noise_level: float = 0.0,
    rng: Optional[np.random.RandomState] = None,
) -> Union[float, np.ndarray]:
    """
    High-fidelity Forrester function (1D):
        f_hf(x) = (6x - 2)^2 * sin(12x - 4)

    Vectorized over numpy arrays of any shape (scalar, 1D (N,), or 2D (N, 1)).
    """
    x_arr = np.asarray(x, dtype=float)
    is_scalar = (x_arr.ndim == 0)

    # Flatten trailing dimension if shape is (N, 1)
    x_val = x_arr.ravel() if (x_arr.ndim == 2 and x_arr.shape[1] == 1) else x_arr
    term1 = (6.0 * x_val - 2.0) ** 2
    term2 = np.sin(12.0 * x_val - 4.0)
    y = term1 * term2

    # Reshape back if input was multi-dimensional
    if x_arr.ndim > 1 and not (x_arr.ndim == 2 and x_arr.shape[1] == 1):
        y = y.reshape(x_arr.shape)

    y_noisy = apply_noise(y, noise_type=noise_type, noise_level=noise_level, rng=rng)
    return float(y_noisy) if is_scalar else y_noisy


def forrester_lf(
    x: Union[float, List[float], np.ndarray],
    noise_type: Optional[str] = None,
    noise_level: float = 0.0,
    rng: Optional[np.random.RandomState] = None,
) -> Union[float, np.ndarray]:
    """
    Low-fidelity Forrester function (canonical formulation):
        f_lf(x) = 0.5 * f_hf(x) + 10*(x - 0.5) - 5

    Vectorized over numpy arrays of any shape.
    """
    x_arr = np.asarray(x, dtype=float)
    is_scalar = (x_arr.ndim == 0)

    x_val = x_arr.ravel() if (x_arr.ndim == 2 and x_arr.shape[1] == 1) else x_arr
    hf_clean = forrester_hf(x_val, noise_type=None, noise_level=0.0)
    y = 0.5 * hf_clean + 10.0 * (x_val - 0.5) - 5.0

    if x_arr.ndim > 1 and not (x_arr.ndim == 2 and x_arr.shape[1] == 1):
        y = y.reshape(x_arr.shape)

    y_noisy = apply_noise(y, noise_type=noise_type, noise_level=noise_level, rng=rng)
    return float(y_noisy) if is_scalar else y_noisy


# ===========================================================================
# 3. Multi-Fidelity Branin Functions (2D)
# ===========================================================================

# Closed-form analytical optima metadata for MF Branin (Dong et al., 2015)
BRANIN_BOUNDS: List[Tuple[float, float]] = [(-5.0, 10.0), (0.0, 15.0)]

BRANIN_GLOBAL_MIN_X: np.ndarray = np.array([-3.78608872, 15.0])
BRANIN_GLOBAL_MIN_Y: float = -333.91603435227887


def _branin_base(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Standard Branin-Hoo base calculation."""
    four_pi_sq = 4.0 * (np.pi ** 2)
    eight_pi = 8.0 * np.pi
    term1 = x2 - (5.1 * (x1 ** 2) / four_pi_sq) + (5.0 * x1 / np.pi) - 6.0
    term2 = 10.0 * (1.0 - (1.0 / eight_pi)) * np.cos(x1)
    return (term1 ** 2) + term2 + 10.0


def mf_branin_hf(
    x: Union[List[float], np.ndarray],
    noise_type: Optional[str] = None,
    noise_level: float = 0.0,
    rng: Optional[np.random.RandomState] = None,
) -> Union[float, np.ndarray]:
    """
    High-fidelity Branin variant (Dong et al., 2015):
        f_hf(x1, x2) = f_base(x1, x2) - 22.5 * x2

    Vectorized over numpy arrays:
    - 1D array of shape (2,) -> returns scalar float
    - 2D array of shape (N, 2) -> returns 1D array of shape (N,)
    """
    x_arr = np.asarray(x, dtype=float)
    is_1d = (x_arr.ndim == 1)
    x2d = np.atleast_2d(x_arr)

    if x2d.shape[1] != 2:
        raise ValueError(f"Branin expects 2 dimensions, got shape {x_arr.shape}")

    x1, x2 = x2d[:, 0], x2d[:, 1]
    fb = _branin_base(x1, x2)
    fh = fb - 22.5 * x2

    fh_noisy = apply_noise(fh, noise_type=noise_type, noise_level=noise_level, rng=rng)
    return float(fh_noisy[0]) if is_1d else fh_noisy


def mf_branin_lf(
    x: Union[List[float], np.ndarray],
    noise_type: Optional[str] = None,
    noise_level: float = 0.0,
    rng: Optional[np.random.RandomState] = None,
) -> Union[float, np.ndarray]:
    """
    Low-fidelity Branin variant (Dong et al., 2015):
        f_lf(x1, x2) = f_base(0.7*x1, 0.7*x2) - 15.75*x2 + 20*(x1 + 0.9)^2 - 50

    Vectorized over numpy arrays.
    """
    x_arr = np.asarray(x, dtype=float)
    is_1d = (x_arr.ndim == 1)
    x2d = np.atleast_2d(x_arr)

    if x2d.shape[1] != 2:
        raise ValueError(f"Branin expects 2 dimensions, got shape {x_arr.shape}")

    x1, x2 = x2d[:, 0], x2d[:, 1]
    fb_scaled = _branin_base(0.7 * x1, 0.7 * x2)
    fl = fb_scaled - 15.75 * x2 + 20.0 * ((x1 + 0.9) ** 2) - 50.0

    fl_noisy = apply_noise(fl, noise_type=noise_type, noise_level=noise_level, rng=rng)
    return float(fl_noisy[0]) if is_1d else fl_noisy


# ===========================================================================
# 4. Result Structure Emulating Pipeline Solver Outputs
# ===========================================================================

class SyntheticResult(dict):
    """
    Dual dictionary/object container matching both:
    1. MultiFidelityEvaluator dict returns (`res['CLmax']`, `res['L_D_max']`, etc.)
    2. LowFidelityEvaluator dataclass returns (`res.CL`, `res.CD`, `res.CL_CD`, etc.)
    """

    def __init__(
        self,
        cl_val: float,
        cd_val: float = 0.05,
        ld_val: Optional[float] = None,
        alpha_stall: float = 15.0,
        fidelity: int = FIDELITY_HIGH,
        actual_area: float = 0.3,
        **kwargs,
    ):
        cl = float(cl_val)
        cd = float(cd_val)
        ld = float(ld_val) if ld_val is not None else (cl / cd if cd > 0 else 0.0)

        data = {
            "CLmax": cl,
            "Cl_at_objective_AoA": cl,
            "L_D_max": ld,
            "objective": ld,
            "objective_aoa_deg": 4.0,
            "data_version": "ld-at-4deg-v1",
            "alpha_stall": float(alpha_stall),
            "alpha_stall_avl": float(alpha_stall),
            "xfoil_stall_aoa": float(alpha_stall),
            "CL0": 0.0,
            "Cm_cruise": 0.0,
            "CD": cd,
            "stall_detected": True,
            "unconverged": False,
            "actual_area": float(actual_area),
            "fidelity": fidelity,
            "objective": cl,
            "polar": {
                "alpha": [0.0, 4.0, 10.0, 15.0],
                "cl": [0.5 * cl, cl, 1.2 * cl, 0.9 * cl],
                "cd": [0.02, cd, 0.06, 0.08],
            },
        }
        data.update(kwargs)
        super().__init__(data)

    # LowFidelityEvaluator / LFResult attribute compatibility
    @property
    def CL(self) -> Optional[float]:
        return self.get("CLmax")

    @property
    def Cl_at_objective_AoA(self) -> Optional[float]:
        return self.get("Cl_at_objective_AoA")

    @property
    def CD(self) -> Optional[float]:
        return self.get("CD")

    @property
    def CL_CD(self) -> Optional[float]:
        return self.get("L_D_max")

    @property
    def stall_aoa(self) -> float:
        return self.get("alpha_stall", 15.0)

    @property
    def stall_detected(self) -> bool:
        return self.get("stall_detected", True)

    @property
    def unconverged(self) -> bool:
        return self.get("unconverged", False)

    @property
    def avl_polar(self) -> Dict[str, list]:
        return self.get("polar", {})

    @property
    def section_results(self) -> Dict[str, Any]:
        return {}

    @property
    def xfoil_stall_aoa(self) -> float:
        return self.get("xfoil_stall_aoa", 15.0)


# ===========================================================================
# 5. SyntheticSolverAdapter
# ===========================================================================

class SyntheticSolverAdapter:
    """
    Unified drop-in adapter that mirrors the interfaces of:
    - `MultiFidelityEvaluator`: `evaluate(X, fidelity) -> dict`
    - `LowFidelityEvaluator`: `evaluate(wing) -> LFResult`
    - `OpenFOAMRunner`: `run_sweep(aoa_list, ...) -> dict`
    - `AVLRunner`: `analyze(wing, ...) -> dict`

    Parameters
    ----------
    benchmark : str
        'forrester' (1D) or 'branin' (2D). Default 'forrester'.
    fidelity : Optional[int]
        Fixed fidelity (FIDELITY_LOW or FIDELITY_HIGH) if replacing a single-fidelity
        runner, or None if replacing MultiFidelityEvaluator (which passes fidelity to evaluate()).
    noise_type : Optional[str]
        'additive', 'multiplicative', or None.
    noise_level : float
        Noise standard deviation. Default 0.0 (off).
    target : str
        'min' or 'max'. Because WingOptimizer maximizes objectives (CLmax),
        benchmarks whose canonical optimum is a MINIMUM (like Forrester f(x*)=-6.02
        or Branin f(x*)=-333.92) are inverted by default (objective = -f(x)) when
        target='min', so the optimizer's maximization finds the true known minimum location.
    target_area : float
        Simulated target wing area for pipeline compatibility. Default 0.3.
    """

    def __init__(
        self,
        benchmark: str = "forrester",
        fidelity: Optional[int] = None,
        noise_type: Optional[str] = None,
        noise_level: float = 0.0,
        target: str = "min",
        target_area: float = 0.3,
        rng: Optional[np.random.RandomState] = None,
        *args,
        **kwargs,
    ):
        self.benchmark = benchmark.lower()
        self.fidelity = fidelity
        self.noise_type = noise_type
        self.noise_level = noise_level
        self.target = target.lower()
        self.target_area = target_area
        self.rng = rng or np.random.RandomState(42)

        # Store extra arguments passed by real runner instantiations to ensure no crashes
        self.extra_kwargs = kwargs

        # Configuration and metadata
        if self.benchmark == "forrester":
            self.param_bounds = FORRESTER_BOUNDS
            self.param_names = ["x"]
            self.known_opt_loc = FORRESTER_GLOBAL_MIN_X
            self.known_opt_val = FORRESTER_GLOBAL_MIN_Y
            self.true_rho = FORRESTER_RHO_TRUE
        elif self.benchmark == "branin":
            self.param_bounds = BRANIN_BOUNDS
            self.param_names = ["x1", "x2"]
            self.known_opt_loc = BRANIN_GLOBAL_MIN_X
            self.known_opt_val = BRANIN_GLOBAL_MIN_Y
            self.true_rho = None
        else:
            raise ValueError(f"Unknown benchmark '{benchmark}'. Expected 'forrester' or 'branin'.")

        logger.info(
            f"[SyntheticSolverAdapter] Initialized benchmark='{self.benchmark}', "
            f"target='{self.target}', noise={self.noise_type}:{self.noise_level}"
        )

    def _extract_vector(self, design_vector: Any) -> np.ndarray:
        """Extracts a numeric parameter vector from array, list, or wing object."""
        if hasattr(design_vector, "span"):
            # wing object: synthesize 1D or 2D vector from geometric properties
            span = getattr(design_vector, "span", 1.0)
            chord = getattr(design_vector, "root_chord", 0.5)
            if self.benchmark == "forrester":
                return np.array([np.clip(span / 2.0, 0.0, 1.0)])
            else:
                return np.array([span, chord])

        arr = np.asarray(design_vector, dtype=float)
        if arr.ndim > 1 and arr.shape[0] == 1:
            arr = arr[0]

        # If higher dimension was passed (e.g. 9D or 29D wing vector), slice first N dims
        expected_dim = len(self.param_bounds)
        if len(arr) > expected_dim:
            arr = arr[:expected_dim]
        elif len(arr) < expected_dim:
            padded = np.zeros(expected_dim)
            padded[:len(arr)] = arr
            arr = padded
        return arr

    def _eval_raw(self, x: np.ndarray, fidelity: int) -> float:
        """Evaluates raw synthetic function at requested fidelity."""
        if self.benchmark == "forrester":
            fn = forrester_hf if fidelity == FIDELITY_HIGH else forrester_lf
            raw_val = float(fn(x[0], noise_type=self.noise_type, noise_level=self.noise_level, rng=self.rng))
        else:
            fn = mf_branin_hf if fidelity == FIDELITY_HIGH else mf_branin_lf
            raw_val = float(fn(x, noise_type=self.noise_type, noise_level=self.noise_level, rng=self.rng))
        return raw_val

    def evaluate(
        self,
        design_vector: Any,
        fidelity: Optional[int] = None,
        *args,
        **kwargs,
    ) -> SyntheticResult:
        """
        Unified evaluation method.

        Implements:
        - `MultiFidelityEvaluator.evaluate(X, fidelity)`
        - `LowFidelityEvaluator.evaluate(wing)`
        """
        fid = fidelity if fidelity is not None else (
            self.fidelity if self.fidelity is not None else FIDELITY_HIGH
        )
        x = self._extract_vector(design_vector)
        raw_val = self._eval_raw(x, fid)

        # Invert sign if target='min' so maximizing CLmax optimizes towards the global minimum
        obj_val = -raw_val if self.target == "min" else raw_val

        # Create dual dict/object result
        return SyntheticResult(
            cl_val=obj_val,
            cd_val=0.05,
            alpha_stall=15.0,
            fidelity=fid,
            actual_area=self.target_area,
            raw_objective=raw_val,
            eval_point=x.tolist(),
        )

    # -----------------------------------------------------------------------
    # OpenFOAMRunner interface compatibility
    # -----------------------------------------------------------------------
    def run_sweep(
        self,
        aoa_list: List[float],
        *args,
        **kwargs,
    ) -> Dict[float, Dict[str, float]]:
        """Matches OpenFOAMRunner.run_sweep signature."""
        res_sweep = {}
        # Pick anchor design vector or default center
        center_x = np.array([0.5 * (b[0] + b[1]) for b in self.param_bounds])
        raw_val = self._eval_raw(center_x, FIDELITY_HIGH)
        obj_val = -raw_val if self.target == "min" else raw_val

        for aoa in aoa_list:
            res_sweep[aoa] = {
                "cl": obj_val,
                "cd": 0.05,
                "cm": 0.0,
            }
        return res_sweep

    # -----------------------------------------------------------------------
    # AVLRunner interface compatibility
    # -----------------------------------------------------------------------
    def analyze(self, wing: Any, *args, **kwargs) -> Dict[str, Any]:
        """Matches AVLRunner.analyze signature."""
        x = self._extract_vector(wing)
        raw_val = self._eval_raw(x, FIDELITY_LOW)
        obj_val = -raw_val if self.target == "min" else raw_val
        return {
            "CLmax": obj_val,
            "CD": 0.05,
            "polar": {
                "alpha": [0.0, 5.0, 10.0, 15.0],
                "cl": [0.5 * obj_val, 0.8 * obj_val, obj_val, 0.9 * obj_val],
                "cd": [0.02, 0.03, 0.05, 0.08],
            },
        }

    # -----------------------------------------------------------------------
    # Adaptive polar CFD bisection compatibility
    # -----------------------------------------------------------------------
    def run_adaptive_polar_cfd(self, wing: Any, actual_area: float, xfoil_stall_aoa: float) -> List[Tuple]:
        """Matches MultiFidelityEvaluator.run_adaptive_polar_cfd signature."""
        x = self._extract_vector(wing)
        raw_val = self._eval_raw(x, FIDELITY_HIGH)
        obj_val = -raw_val if self.target == "min" else raw_val
        return [
            (0.0, 0.5 * obj_val, 0.02, 0.0),
            (10.0, obj_val, 0.05, 0.0),
            (15.0, 0.9 * obj_val, 0.08, 0.0),
        ]
