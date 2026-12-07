"""
CFD_machine_learning.py
=======================
Multi-fidelity Bayesian Optimization for aerodynamic wing design.

Architecture
------------
- One co-kriging GP surrogate per output metric (CLmax, L_D_max, etc.)
- Co-kriging fuses cheap XFLR5 evaluations with expensive OpenFOAM evaluations
- Acquisition functions: EI, UCB, PI (all scalarised per metric)
- Multi-objective: NSGA-II-style non-dominated sorting -> Pareto front
- Plotting: convergence history, prediction quality, feature importance

Dependencies: numpy, scipy, scikit-learn, matplotlib
"""

from __future__ import annotations
import warnings
import itertools
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, minimize_scalar
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    Matern, ConstantKernel as C, WhiteKernel
)
from sklearn.preprocessing import StandardScaler
import logging

# Configure logging
logger = logging.getLogger(__name__)


warnings.filterwarnings("ignore")
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable, Union
if __package__:
    from .surrogate_guard import HighFidelitySurrogate
else:
    from surrogate_guard import HighFidelitySurrogate

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, minimize_scalar
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    Matern, ConstantKernel as C, WhiteKernel
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Fidelity level constants
# ---------------------------------------------------------------------------
FIDELITY_LOW  = 0   # AVL
FIDELITY_HIGH = 1   # OpenFOAM


# ===========================================================================
# Co-Kriging surrogate (Kennedy & O'Hagan, 2000)
# ===========================================================================

class CoKrigingSurrogate:
    """
    Two-level co-kriging surrogate for one scalar output metric.

    The model is:
        f_high(x) = rho * f_low(x) + delta(x)

    where f_low is a GP fitted to low-fidelity data and delta is a GP
    fitted to the *residual* at high-fidelity sites.
    """

    MIN_HF_FOR_COKRIGING = 5

    # -----------------------------------------------------------------------
    # Rho grid-search configuration
    # -----------------------------------------------------------------------
    # Range is intentionally wide in log-space so the optimiser is never
    # artificially constrained by a narrow linear interval. The log-prior
    # regularisation (see RHO_REG_STRENGTH) handles bias toward rho≈1.
    # Keep the search highly permissive so a true correlation near 1 is not
    # spuriously pushed against a tight finite bound by noise.
    RHO_GRID_LO: float = 0.01
    RHO_GRID_HI: float = 100.0
    RHO_GRID_N:  int   = 300   # coarse bracket for a continuous log-space refinement

    # Log-prior regularisation strength for rho.
    # log_posterior = LML - (RHO_REG_STRENGTH / n_high) * (rho - 1)^2
    # This pulls rho toward 1.0 when n_high is small, preventing the
    # optimiser from over-fitting rho to noise in sparse HF datasets.
    # Default 2.0 gives lambda_reg=0.2 at n_high=10 — a mild prior.
    RHO_REG_STRENGTH: float = 2.0

    # -----------------------------------------------------------------------
    # GP kernel length-scale bounds (applied to ARD Matern component).
    # X inputs are StandardScaler-normalised, so length_scales in [0.05, 20]
    # for gp_low (many LF samples) and [0.1, 10] for gp_delta (sparse HF)
    # are far more physically meaningful than the sklearn default (1e-5, 1e5).
    # Tighter bounds prevent theta from saturating at numerical extrema.
    # These are class-level defaults; override via __init__ parameters.
    # -----------------------------------------------------------------------
    GP_LS_BOUNDS_LOW:   Tuple[float, float] = (0.05, 20.0)
    GP_LS_BOUNDS_DELTA: Tuple[float, float] = (0.10, 10.0)

    # Threshold (in log-space) below which a theta value is considered
    # saturated on a kernel bound.  0.01 ≈ 1% of the log-bound range.
    _THETA_SAT_TOL: float = 0.05

    def __init__(self, metric_name: str,
                 noise_low: float = 1e-3,
                 noise_high: float = 1e-4,
                 rho_reg_strength: Optional[float] = None,
                 gp_ls_bounds_low: Optional[Tuple[float, float]] = None,
                 gp_ls_bounds_delta: Optional[Tuple[float, float]] = None):
        self.metric_name = metric_name
        self.noise_low   = noise_low
        self.noise_high  = noise_high

        # Per-instance overrides for class-level constants (backward-compatible:
        # None → use class default).  Stored so they survive get_state/set_state.
        self._rho_reg_strength  = rho_reg_strength if rho_reg_strength is not None \
            else self.RHO_REG_STRENGTH
        self._gp_ls_bounds_low   = gp_ls_bounds_low   if gp_ls_bounds_low   is not None \
            else self.GP_LS_BOUNDS_LOW
        self._gp_ls_bounds_delta = gp_ls_bounds_delta if gp_ls_bounds_delta is not None \
            else self.GP_LS_BOUNDS_DELTA

        # Scalers 
        self.x_scaler = StandardScaler()
        self.y_scaler_low  = StandardScaler()
        self.y_scaler_high = StandardScaler()

        # Low-fidelity GP (f_low)
        # length_scale_bounds tightened vs sklearn default to avoid saturation
        # on sparse normalised inputs (see GP_LS_BOUNDS_LOW class constant).
        kernel_low = (
            C(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.ones(1),
                     length_scale_bounds=self._gp_ls_bounds_low, nu=2.5)
            + WhiteKernel(noise_level=noise_low, noise_level_bounds=(1e-6, 1e-1))
        )
        # FIXED: Ensure normalize_y=True on the LF GP
        self.gp_low = GaussianProcessRegressor(
            kernel=kernel_low, n_restarts_optimizer=5,
            normalize_y=True, alpha=0.0, random_state=0
        )

        # Scale factor rho
        self.rho: float = 1.0
        self.cokriging_active: bool = False

        # Discrepancy GP (delta = f_high - rho * f_low)
        # FIXED: Matern(nu=2.5) + WhiteKernel noise term to prevent overconfident predictions
        # length_scale_bounds tightened vs sklearn default (see GP_LS_BOUNDS_DELTA).
        delta_kernel = (
            Matern(length_scale=np.ones(1),
                   length_scale_bounds=self._gp_ls_bounds_delta, nu=2.5)
            + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e-1))
        )
        self.gp_delta = GaussianProcessRegressor(
            kernel=delta_kernel,
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=5,
            random_state=0
        )

        # Raw data stores
        self.X_low:  Optional[np.ndarray] = None
        self.y_low:  Optional[np.ndarray] = None
        self.X_high: Optional[np.ndarray] = None
        self.y_high: Optional[np.ndarray] = None

        self._fitted = False
        self._last_residuals: Optional[np.ndarray] = None

        # Tracks training-set state at the most recent .fit() call, for diagnostics
        self._fit_n_low: int = 0
        self._fit_n_high: int = 0
        self._fit_X_low_hash: Optional[int] = None
        self._fit_X_high_hash: Optional[int] = None

    def _ensure_gp_delta(self) -> None:
        """Recreate discrepancy GP if it was cleared during low-HF co-kriging bypass."""
        if self.gp_delta is not None:
            return
        delta_kernel = (
            Matern(length_scale=np.ones(1),
                   length_scale_bounds=self._gp_ls_bounds_delta, nu=2.5)
            + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e-1))
        )
        self.gp_delta = GaussianProcessRegressor(
            kernel=delta_kernel,
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=5,
            random_state=0,
        )

    def add_low_fidelity(self, X: np.ndarray, y: np.ndarray) -> None:
        X, y = np.atleast_2d(X), np.atleast_1d(y)
        if self.X_low is None:
            self.X_low, self.y_low = X, y
        else:
            self.X_low  = np.vstack([self.X_low,  X])
            self.y_low  = np.concatenate([self.y_low, y])

    def add_high_fidelity(self, X: np.ndarray, y: np.ndarray) -> None:
        X, y = np.atleast_2d(X), np.atleast_1d(y)
        if self.X_high is None:
            self.X_high, self.y_high = X, y
        else:
            self.X_high = np.vstack([self.X_high, X])
            self.y_high = np.concatenate([self.y_high, y])

    def fit(self) -> None:
        # Fit the co-kriging surrogate to the current low- and high-fidelity datasets.
        if self.X_low is None or len(self.y_low) < 2:
            # Not enough data for a full GP fit yet
            return

        # FIXED: Fit x_scaler on the union of low and high fidelity inputs
        if self.X_high is not None and len(self.y_high) >= 1:
            X_all = np.vstack([self.X_low, self.X_high])
        else:
            X_all = self.X_low
        self.x_scaler.fit(X_all)
        
        X_low_s = self.x_scaler.transform(self.X_low)
        y_low_s = self.y_scaler_low.fit_transform(self.y_low.reshape(-1, 1)).ravel()

        n_feat = X_low_s.shape[1]
        for gp in (self.gp_low, self.gp_delta):
            if gp is None:
                continue
            # FIXED: Find and initialize Matern component recursively to support different kernel architectures
            matern_kernel = None
            def find_matern(k):
                from sklearn.gaussian_process.kernels import Matern
                if isinstance(k, Matern):
                    return k
                for attr in ('k1', 'k2'):
                    if hasattr(k, attr):
                        res = find_matern(getattr(k, attr))
                        if res is not None:
                            return res
                return None
            
            matern_kernel = find_matern(gp.kernel)
            if matern_kernel is not None:
                try:
                    if len(np.atleast_1d(matern_kernel.length_scale)) != n_feat:
                        matern_kernel.length_scale = np.ones(n_feat)
                        if gp is self.gp_delta:
                            matern_kernel.length_scale_bounds = [self._gp_ls_bounds_delta] * n_feat
                        else:
                            matern_kernel.length_scale_bounds = [self._gp_ls_bounds_low] * n_feat
                except Exception as e:
                    logger.warning(f"Error updating length_scale for kernel: {e}")

        # FIXED: Re-fit low-fi GP on updated scale data
        self.gp_low.fit(X_low_s, y_low_s)
        # [Fix 2] Check for kernel saturation after gp_low fit
        self._check_kernel_saturation(self.gp_low, "gp_low")

        # Record training-state snapshot for diagnostics
        self._fit_n_low = len(self.y_low) if self.y_low is not None else 0
        self._fit_n_high = len(self.y_high) if self.y_high is not None else 0
        self._fit_X_low_hash = int(hash(self.X_low.tobytes())) if self.X_low is not None else None
        self._fit_X_high_hash = int(hash(self.X_high.tobytes())) if self.X_high is not None else None

        n_high = self.n_high
        if n_high < self.MIN_HF_FOR_COKRIGING:
            self.rho = 1.0
            self.gp_delta = None
            self.cokriging_active = False
            self._last_residuals = None
            if n_high > 0:
                logger.warning(
                    f"[CoKriging] n_high={n_high} < {self.MIN_HF_FOR_COKRIGING}, "
                    "preskačem rho/delta fit. Uporabljam mu_low/sigma_low direktno."
                )
            self._fitted = True
            return

        self._ensure_gp_delta()
        X_high_s = self.x_scaler.transform(self.X_high)
        mu_low_at_high_s, _ = self.gp_low.predict(X_high_s, return_std=True)
        mu_low_orig = self.y_scaler_low.inverse_transform(mu_low_at_high_s.reshape(-1, 1)).ravel()

        # [Fix 1] Optimise rho via marginal likelihood + log-prior regularisation.
        # The search is performed in log-space, not linear space, so the natural
        # scale is multiplicative and a true rho≈1 is not forced to a boundary.
        lo, hi = self.RHO_GRID_LO, self.RHO_GRID_HI
        logger.info(
            f"[CoKriging] rho grid (log-space): metric='{self.metric_name}' "
            f"lo={lo}, hi={hi}, n={self.RHO_GRID_N}, "
            f"reg_strength={self._rho_reg_strength:.3f}, n_high={n_high}"
        )
        rho_candidates = np.logspace(np.log10(lo), np.log10(hi), num=self.RHO_GRID_N)
        lambda_reg = self._rho_reg_strength / max(n_high, 1)
        best_log_posterior = -np.inf
        best_rho = 1.0
        best_gp_delta_kernel_theta = None
        best_y_scaler_high = None

        from sklearn.base import clone
        best_lml = -np.inf
        best_penalty = 0.0

        # Coarse grid scan to bracket the optimum, then continuous refinement in
        # log-space. This prevents rho from being locked to a discrete grid artifact
        # where multiple genuinely different datasets resolve to the same candidate.
        def objective_rho(log_rho: float) -> float:
            rho_cand = float(np.exp(log_rho))
            residuals_cand = self.y_high - rho_cand * mu_low_orig
            temp_scaler = StandardScaler()
            y_res_s_cand = temp_scaler.fit_transform(residuals_cand.reshape(-1, 1)).ravel()

            gp_temp = clone(self.gp_delta)
            gp_temp.random_state = self.gp_delta.random_state
            gp_temp.fit(X_high_s, y_res_s_cand)

            lml = gp_temp.log_marginal_likelihood()
            penalty = lambda_reg * (rho_cand - 1.0) ** 2
            return -(lml - penalty)

        # First, find the best coarse candidate.
        for rho_cand in rho_candidates:
            residuals_cand = self.y_high - rho_cand * mu_low_orig
            temp_scaler = StandardScaler()
            y_res_s_cand = temp_scaler.fit_transform(residuals_cand.reshape(-1, 1)).ravel()

            gp_temp = clone(self.gp_delta)
            gp_temp.random_state = self.gp_delta.random_state
            gp_temp.fit(X_high_s, y_res_s_cand)

            lml = gp_temp.log_marginal_likelihood()
            penalty = lambda_reg * (rho_cand - 1.0) ** 2
            log_posterior = lml - penalty
            if log_posterior > best_log_posterior:
                best_log_posterior = log_posterior
                best_lml = lml
                best_penalty = penalty
                best_rho = rho_cand
                best_gp_delta_kernel_theta = gp_temp.kernel_.theta
                best_y_scaler_high = temp_scaler

        log_lo = np.log(lo)
        log_hi = np.log(hi)
        log_best = np.log(best_rho)
        bracket_lo = max(log_lo, log_best - 2.0 * (log_hi - log_lo) / self.RHO_GRID_N)
        bracket_hi = min(log_hi, log_best + 2.0 * (log_hi - log_lo) / self.RHO_GRID_N)
        if bracket_lo >= bracket_hi:
            bracket_lo, bracket_hi = log_lo, log_hi

        res = minimize_scalar(
            objective_rho,
            bounds=(bracket_lo, bracket_hi),
            method='bounded',
            options={'xatol': 1e-6, 'maxiter': 200}
        )
        refined_rho = float(np.exp(res.x))
        if res.success and np.isfinite(res.fun):
            # Recompute the selected GP with the refined rho to maintain the
            # same downstream code path.
            residuals_refined = self.y_high - refined_rho * mu_low_orig
            refined_scaler = StandardScaler()
            y_res_s_refined = refined_scaler.fit_transform(residuals_refined.reshape(-1, 1)).ravel()
            gp_refined = clone(self.gp_delta)
            gp_refined.random_state = self.gp_delta.random_state
            gp_refined.fit(X_high_s, y_res_s_refined)

            refined_lml = gp_refined.log_marginal_likelihood()
            refined_penalty = lambda_reg * (refined_rho - 1.0) ** 2
            refined_log_posterior = refined_lml - refined_penalty
            if refined_log_posterior > best_log_posterior:
                best_log_posterior = refined_log_posterior
                best_lml = refined_lml
                best_penalty = refined_penalty
                best_rho = refined_rho
                best_gp_delta_kernel_theta = gp_refined.kernel_.theta
                best_y_scaler_high = refined_scaler

        self.rho = float(best_rho)
        self.cokriging_active = True
        logger.info(
            f"[CoKriging] Fitted rho for metric '{self.metric_name}': {self.rho:.4f} "
            f"(log_posterior={best_log_posterior:.4f} | LML={best_lml:.4f}, penalty={best_penalty:.4f}, "
            f"lambda_reg={lambda_reg:.4f}, n_high={n_high})"
        )

        # Saturation check in log-space: a rho value within 1% of a bound in
        # log-space is effectively pinned to the edge of the search range and is a
        # sign that the fit is degenerate / under-resolved.
        log_lo = np.log10(lo)
        log_hi = np.log10(hi)
        log_rho = np.log10(self.rho)
        rel_to_lower = abs(log_rho - log_lo) / max(abs(log_hi - log_lo), 1e-12)
        rel_to_upper = abs(log_hi - log_rho) / max(abs(log_hi - log_lo), 1e-12)
        if min(rel_to_lower, rel_to_upper) < 0.01:
            logger.warning(
                f"[CoKriging] rho={self.rho:.6f} sits within 1% of the log-space bound "
                f"[{lo}, {hi}] for metric '{self.metric_name}' (n_high={n_high}). "
                "This indicates bound saturation / degenerate fit and should be treated as an unreliable rho estimate."
            )

        residuals = self.y_high - self.rho * mu_low_orig
        self._last_residuals = residuals.copy()
        if best_y_scaler_high is not None:
            self.y_scaler_high = best_y_scaler_high
            y_res_s = self.y_scaler_high.transform(residuals.reshape(-1, 1)).ravel()
        else:
            self.y_scaler_high = StandardScaler()
            y_res_s = self.y_scaler_high.fit_transform(residuals.reshape(-1, 1)).ravel()

        try:
            self.gp_delta.kernel.theta = best_gp_delta_kernel_theta
        except Exception:
            pass
        self.gp_delta.fit(X_high_s, y_res_s)
        # [Fix 2] Check for kernel saturation after gp_delta fit
        self._check_kernel_saturation(self.gp_delta, "gp_delta")
        self._fitted = True

    # ------------------------------------------------------------------
    # [Fix 2] Kernel saturation diagnostics helpers
    # ------------------------------------------------------------------

    def _get_dim_labels(self, gp_name: str, n_theta: int) -> List[str]:
        """Generate human-readable labels distinguishing constant, length_scale, and noise terms."""
        if gp_name == "gp_low":
            # Kernel structure: C * Matern + WhiteKernel
            # theta: [ln(C), ln(ls_0), ..., ln(ls_k), ln(noise)]
            labels = ["constant"]
            n_ls = n_theta - 2
            for i in range(max(0, n_ls)):
                labels.append(f"ls_dim_{i}")
            if len(labels) < n_theta:
                labels.append("noise_level")
            return labels
        else:
            # Kernel structure: Matern + WhiteKernel
            # theta: [ln(ls_0), ..., ln(ls_k), ln(noise)]
            labels = []
            n_ls = n_theta - 1
            for i in range(max(0, n_ls)):
                labels.append(f"ls_dim_{i}")
            if len(labels) < n_theta:
                labels.append("noise_level")
            return labels

    def _check_kernel_saturation(self, gp, gp_name: str) -> None:
        """Log a WARNING for every kernel parameter that is saturated on a bound."""
        if gp is None or not hasattr(gp, "kernel_"):
            return
        try:
            theta = gp.kernel_.theta          # log-space hyperparameters
            bounds = gp.kernel_.bounds         # (n_params, 2) log-space bounds
            labels = self._get_dim_labels(gp_name, len(theta))
            for i, (th, (b_lo, b_hi)) in enumerate(zip(theta, bounds)):
                near_lo = (abs(th - b_lo) < self._THETA_SAT_TOL) and not np.isneginf(b_lo)
                near_hi = (abs(th - b_hi) < self._THETA_SAT_TOL) and not np.isposinf(b_hi)
                if near_lo or near_hi:
                    bound_label = "lo" if near_lo else "hi"
                    param_lbl = labels[i] if i < len(labels) else f"dim_{i}"
                    logger.warning(
                        f"[GP fit] [{self.metric_name}] {gp_name} dim {i} ({param_lbl}): "
                        f"theta={th:.4f} nasičen na {bound_label} bound "
                        f"[{b_lo:.4f}, {b_hi:.4f}] — "
                        "GP nima dovolj podatkov za to dimenzijo"
                    )
        except Exception as e:
            logger.debug(f"[GP fit] _check_kernel_saturation failed for {gp_name}: {e}")

    def get_kernel_diagnostics(self) -> dict:
        """
        Return per-dimension kernel theta values and saturation flags for both
        gp_low and gp_delta. Saturated means the fitted value is within
        _THETA_SAT_TOL of a kernel bound (in log-space).
        Distinguishes length_scale dimensions from constant and noise components.

        Returns
        -------
        dict with keys 'gp_low' and 'gp_delta', each a list of dicts:
            {'dim': int, 'label': str, 'theta': float, 'bound_lo': float, 'bound_hi': float,
             'saturated_lo': bool, 'saturated_hi': bool}
        """
        result: Dict[str, Optional[list]] = {"gp_low": None, "gp_delta": None}
        for gp, key in [(self.gp_low, "gp_low"), (self.gp_delta, "gp_delta")]:
            if gp is None or not hasattr(gp, "kernel_"):
                continue
            try:
                theta  = gp.kernel_.theta
                bounds = gp.kernel_.bounds
                labels = self._get_dim_labels(key, len(theta))
                entries = []
                for i, (th, (b_lo, b_hi)) in enumerate(zip(theta, bounds)):
                    sat_lo = (abs(th - b_lo) < self._THETA_SAT_TOL) and not np.isneginf(b_lo)
                    sat_hi = (abs(th - b_hi) < self._THETA_SAT_TOL) and not np.isposinf(b_hi)
                    entries.append({
                        "dim": i,
                        "label": labels[i] if i < len(labels) else f"dim_{i}",
                        "theta": float(th),
                        "bound_lo": float(b_lo) if not np.isneginf(b_lo) else None,
                        "bound_hi": float(b_hi) if not np.isposinf(b_hi) else None,
                        "saturated_lo": bool(sat_lo),
                        "saturated_hi": bool(sat_hi),
                    })
                result[key] = entries
            except Exception as e:
                logger.debug(f"get_kernel_diagnostics failed for {key}: {e}")
        return result

    def get_state(self) -> dict:
        """Returns serialisable state of the surrogate."""
        state = {
            "rho": float(self.rho),
            "cokriging_active": bool(self.cokriging_active),
            "fitted": bool(self._fitted),
            "gp_low_theta": self.gp_low.kernel_.theta.tolist() if hasattr(self.gp_low, "kernel_") else None,
            "gp_delta_theta": (
                self.gp_delta.kernel_.theta.tolist()
                if self.gp_delta is not None and hasattr(self.gp_delta, "kernel_")
                else None
            ),
            # [Fix 1+2] Persist per-instance config overrides for backward compat
            "rho_reg_strength":  float(self._rho_reg_strength),
            "gp_ls_bounds_low":  list(self._gp_ls_bounds_low),
            "gp_ls_bounds_delta": list(self._gp_ls_bounds_delta),
        }
        return state

    def set_state(self, state: dict) -> None:
        """Restores surrogate state from dict (backward compatible with old checkpoints)."""
        self.rho = state.get("rho", 1.0)
        self.cokriging_active = state.get("cokriging_active", False)
        # Don't restore _fitted yet, let fit() do it to ensure consistency
        self._fitted = False

        # [Fix 1+2] Restore per-instance config if present; fall back to class defaults
        # for old checkpoints that predate these fields.
        self._rho_reg_strength   = float(state.get("rho_reg_strength",  self.RHO_REG_STRENGTH))
        ls_low   = state.get("gp_ls_bounds_low")
        ls_delta = state.get("gp_ls_bounds_delta")
        self._gp_ls_bounds_low   = tuple(ls_low)   if ls_low   is not None else self.GP_LS_BOUNDS_LOW
        self._gp_ls_bounds_delta = tuple(ls_delta) if ls_delta is not None else self.GP_LS_BOUNDS_DELTA

        # We need to know n_feat to restore theta.
        # Attempt to infer it from the theta itself if available.
        low_theta = state.get("gp_low_theta")
        if low_theta is not None:
            # theta for C * Matern + White is [ln(C), ln(length_scale...), ln(noise)]
            # so n_feat = len(theta) - 2
            n_feat = len(low_theta) - 2

            # FIXED: Set length scale dimensions recursively before restoring theta
            if self.cokriging_active:
                self._ensure_gp_delta()
            for gp in (self.gp_low, self.gp_delta):
                if gp is None:
                    continue
                def find_matern(k):
                    from sklearn.gaussian_process.kernels import Matern
                    if isinstance(k, Matern):
                        return k
                    for attr in ('k1', 'k2'):
                        if hasattr(k, attr):
                            res = find_matern(getattr(k, attr))
                            if res is not None:
                                return res
                    return None
                matern = find_matern(gp.kernel)
                if matern is not None:
                    matern.length_scale = np.ones(n_feat)
                    if gp is self.gp_delta:
                        matern.length_scale_bounds = [self._gp_ls_bounds_delta] * n_feat
                    else:
                        matern.length_scale_bounds = [self._gp_ls_bounds_low] * n_feat

            try:
                # Only load parameters if sizes match the new kernel structures
                if len(low_theta) == len(self.gp_low.kernel.theta):
                    self.gp_low.kernel.theta = np.array(low_theta)
                else:
                    logger.warning(f"GP low theta parameter count mismatch (checkpoint has {len(low_theta)}, current has {len(self.gp_low.kernel.theta)}). Skipping.")

                delta_theta = state.get("gp_delta_theta")
                if delta_theta is not None and self.gp_delta is not None:
                    if len(delta_theta) == len(self.gp_delta.kernel.theta):
                        self.gp_delta.kernel.theta = np.array(delta_theta)
                    else:
                        logger.warning(f"GP delta theta parameter count mismatch (checkpoint has {len(delta_theta)}, current has {len(self.gp_delta.kernel.theta)}). Skipping.")
            except Exception as e:
                logger.warning(f"Could not restore GP theta: {e}")

    @staticmethod
    def _get_matern_lengthscale(gp) -> Optional[np.ndarray]:
        """Extract the ARD lengthscale array from a fitted GP's Matern kernel."""
        if gp is None or not hasattr(gp, "kernel_"):
            return None
        def _find_matern(k):
            from sklearn.gaussian_process.kernels import Matern
            if isinstance(k, Matern):
                return k
            for attr in ("k1", "k2"):
                if hasattr(k, attr):
                    res = _find_matern(getattr(k, attr))
                    if res is not None:
                        return res
            return None
        matern = _find_matern(gp.kernel_)
        if matern is None:
            return None
        return np.atleast_1d(matern.length_scale).copy()

    def get_ard_lengthscales(self) -> Dict[str, Optional[np.ndarray]]:
        """Return ARD lengthscales for the LF GP and (if active) the delta GP."""
        return {
            "gp_low": self._get_matern_lengthscale(self.gp_low),
            "gp_delta": self._get_matern_lengthscale(self.gp_delta) if self.cokriging_active else None,
        }

    def get_diagnostics(self) -> dict:
        """Return surrogate fit/predict diagnostics for logging and monitoring."""
        diag = {
            "n_high": self.n_high,
            "n_low": self.n_low,
            "cokriging_active": self.cokriging_active,
            "rho": self.rho,
            "rho_reg_strength": self._rho_reg_strength,
            "rho_grid_lo": self.RHO_GRID_LO,
            "rho_grid_hi": self.RHO_GRID_HI,
            "gp_delta_theta": (
                self.gp_delta.kernel_.theta.tolist()
                if self.gp_delta is not None and hasattr(self.gp_delta, "kernel_")
                else None
            ),
            "residual_variance": (
                float(np.var(self._last_residuals))
                if self._last_residuals is not None
                else None
            ),
            # Training-set state at last .fit() call
            "fit_n_low": self._fit_n_low,
            "fit_n_high": self._fit_n_high,
            "fit_X_low_hash": self._fit_X_low_hash,
            "fit_X_high_hash": self._fit_X_high_hash,
            # [Fix 2] Per-dimension kernel saturation flags
            "kernel_diagnostics": self.get_kernel_diagnostics(),
        }
        return diag

    def predict(self, X: np.ndarray, return_std: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if not self._fitted:
            X = np.atleast_2d(X)
            return np.zeros(X.shape[0]), (np.ones(X.shape[0]) if return_std else None)

        X = np.atleast_2d(X)
        X_s = self.x_scaler.transform(X)

        mu_low_s, std_low_s = self.gp_low.predict(X_s, return_std=True)
        mu_low = self.y_scaler_low.inverse_transform(mu_low_s.reshape(-1, 1)).ravel()
        std_low = std_low_s * self.y_scaler_low.scale_[0]

        if not self.cokriging_active:
            n_high = self.n_high
            if n_high > 0:
                inflation_factor = 1.0 + (self.MIN_HF_FOR_COKRIGING - n_high) / self.MIN_HF_FOR_COKRIGING
            else:
                inflation_factor = 1.5
            mu = mu_low
            std = std_low * inflation_factor
        else:
            mu_delta_s, std_delta_s = self.gp_delta.predict(X_s, return_std=True)
            mu_delta = self.y_scaler_high.inverse_transform(mu_delta_s.reshape(-1, 1)).ravel()
            std_delta = std_delta_s * self.y_scaler_high.scale_[0]

            mu  = self.rho * mu_low  + mu_delta
            var = (self.rho * std_low) ** 2 + std_delta ** 2
            std = np.sqrt(np.maximum(var, 0.0))

        return mu, (std if return_std else None)

    @property
    def y_std_high(self) -> float:
        """Returns observed standard deviation of high-fidelity data, or low-fi if high-fi sparse."""
        if self.y_high is not None and len(self.y_high) >= 2:
            return float(np.std(self.y_high))
        if self.y_low is not None and len(self.y_low) >= 2:
            return float(np.std(self.y_low))
        return 1.0 # Default fallback


    @property
    def best_high_fi(self) -> float:
        if self.y_high is not None and len(self.y_high) > 0:
            return float(np.max(self.y_high))
        if self.y_low is not None and len(self.y_low) > 0:
            return float(np.max(self.y_low))
        return 0.0

    @property
    def n_low(self) -> int:
        return len(self.y_low) if self.y_low is not None else 0

    @property
    def n_high(self) -> int:
        return len(self.y_high) if self.y_high is not None else 0


# ===========================================================================
# Acquisition functions
# ===========================================================================

def _acquisition_EI(mu: np.ndarray, sigma: np.ndarray, f_best: float, xi: float = 0.1) -> np.ndarray:
    """
    Expected Improvement acquisition function.
    Unlike PI, the sigma * norm.pdf(Z) term explicitly rewards uncertainty,
    driving exploration into unsampled regions. This is critical when
    HF evaluations are sparse relative to the design space dimensionality.
    xi controls exploration: high (0.3-0.5) = explore, low (0.01) = exploit.
    """
    sigma = np.maximum(sigma, 1e-9)
    Z = (mu - f_best - xi) / sigma
    return (mu - f_best - xi) * norm.cdf(Z) + sigma * norm.pdf(Z)

def _acquisition_PI(mu: np.ndarray, sigma: np.ndarray, f_best: float, xi: float = 0.01) -> np.ndarray:
    sigma = np.maximum(sigma, 1e-9)
    Z = (mu - f_best - xi) / sigma
    return norm.cdf(Z)

def _acquisition_UCB(mu: np.ndarray, sigma: np.ndarray, kappa: float = 2.576) -> np.ndarray:
    return mu + kappa * sigma

def xi_schedule(n_hf_completed: int, n_hf_total: int = 50,
                xi_start: float = 0.15, xi_end: float = 0.01) -> float:
    """
    Linearly decays xi from xi_start (exploration) to xi_end (exploitation)
    as the HF budget is consumed. Exploration-first strategy is optimal
    for sparse HF regimes in high-dimensional spaces.
    """
    progress = np.clip(n_hf_completed / max(n_hf_total, 1), 0.0, 1.0)
    return float(xi_start * (1.0 - progress) + xi_end * progress)

ACQUISITION_FNS = {'EI': _acquisition_EI, 'PI': _acquisition_PI, 'UCB': _acquisition_UCB}


# ===========================================================================
# Pareto utilities
# ===========================================================================

def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a >= b) and np.any(a > b))

def non_dominated_sort(Y: np.ndarray) -> List[List[int]]:
    n = len(Y)
    domination_count = np.zeros(n, dtype=int)
    dominated_set = [[] for _ in range(n)]
    fronts = [[]]

    for i, j in itertools.combinations(range(n), 2):
        if _dominates(Y[i], Y[j]):
            dominated_set[i].append(j)
            domination_count[j] += 1
        elif _dominates(Y[j], Y[i]):
            dominated_set[j].append(i)
            domination_count[i] += 1

    fronts[0] = [i for i in range(n) if domination_count[i] == 0]
    current_front = 0
    while fronts[current_front]:
        next_front = []
        for i in fronts[current_front]:
            for j in dominated_set[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        current_front += 1
        fronts.append(next_front)
    return [f for f in fronts if f]


# ===========================================================================
# Main optimizer
# ===========================================================================

@dataclass
class Observation:
    X: np.ndarray
    y: Dict[str, float]
    fidelity: int
    is_baseline: bool = False  # Tag to prevent re-evaluation on checkpoint resume
    converged: bool = True

class WingOptimizer:
    METRICS_DEFAULT = ['CLmax', 'L_D_max', 'alpha_stall', 'CL0', 'Cm_cruise']
    OBJECTIVE_CL_METRIC = 'Cl_at_objective_AoA'

    def __init__(self, param_bounds: List[Tuple[float, float]], param_names: List[str], metrics: Optional[List[str]] = None, acq_method: str = 'EI'):
        self.param_bounds = np.array(param_bounds)
        self.param_names  = param_names
        self.metrics      = metrics or self.METRICS_DEFAULT
        self.acq_method   = acq_method.upper()
        self.surrogates   = {m: CoKrigingSurrogate(m) for m in self.metrics} #Za vsak metric ustvarimo CoKrigingSurrogate
        self._observations: List[Observation] = []
        self.X_observed: Optional[np.ndarray] = None
        self.y_observed: Dict[str, np.ndarray] = {m: np.array([]) for m in self.metrics}

    def add_observations(self, X: np.ndarray, y: Dict[str, np.ndarray], fidelity: int = FIDELITY_HIGH, fit: bool = True, is_baseline: bool = False) -> None:
        X = np.atleast_2d(X)
        for i in range(X.shape[0]):
            converged = y.get("converged")
            if converged is not None:
                converged_values = np.asarray(converged).reshape(-1)
                converged_value = bool(converged_values[i]) if converged_values.size > i else bool(converged_values[0])
                if not converged_value:
                    continue

            yi = {}
            row_valid = True
            for m in self.metrics:
                try:
                    source_key = m
                    if m == "CLmax" and m not in y and self.OBJECTIVE_CL_METRIC in y:
                        source_key = self.OBJECTIVE_CL_METRIC
                    if source_key not in y:
                        continue
                    raw_values = np.asarray(y[source_key]).reshape(-1)
                    if raw_values.size <= i:
                        continue
                    raw = raw_values[i]
                    val = float(raw)
                except (TypeError, ValueError, IndexError):
                    row_valid = False
                    continue
                if not np.isfinite(val):
                    row_valid = False
                    continue
                yi[m] = val
            if not row_valid:
                continue

            if "L_D_max" in y:
                ld_values = np.asarray(y["L_D_max"]).reshape(-1)
                if ld_values.size <= i or not np.isfinite(float(ld_values[i])):
                    continue

            cl_source = y.get("CLmax")
            if cl_source is None:
                cl_source = y.get(self.OBJECTIVE_CL_METRIC)
            if cl_source is not None:
                cl_values = np.asarray(cl_source).reshape(-1)
                if cl_values.size <= i or not np.isfinite(float(cl_values[i])):
                    continue

            self._observations.append(
                Observation(X[i], yi, fidelity, is_baseline=is_baseline, converged=True)
            )
            for m in self.metrics:
                source_key = m
                if m == "CLmax" and m not in y and self.OBJECTIVE_CL_METRIC in y:
                    source_key = self.OBJECTIVE_CL_METRIC
                if source_key in y and y[source_key][i] is not None:
                    val = np.atleast_1d(y[source_key][i])
                    if np.all(np.isfinite(val)):
                        if fidelity == FIDELITY_LOW: self.surrogates[m].add_low_fidelity(X[[i]], val)
                        else: self.surrogates[m].add_high_fidelity(X[[i]], val)
            
            if fidelity == FIDELITY_HIGH:
                self.X_observed = X[[i]] if self.X_observed is None else np.vstack([self.X_observed, X[[i]]])
                for m in self.metrics:
                    source_key = m
                    if m == "CLmax" and m not in y and self.OBJECTIVE_CL_METRIC in y:
                        source_key = self.OBJECTIVE_CL_METRIC
                    if source_key not in y:
                        continue
                    val_raw = y[source_key][i]
                    try:
                        val = float(val_raw) if val_raw is not None else 0.0
                    except (TypeError, ValueError):
                        val = 0.0
                    if np.isfinite(val):
                        self.y_observed[m] = np.concatenate([self.y_observed[m], np.atleast_1d(val)])
                    
        if fit:
            for m in self.metrics:
                # Replace NaNs in y_observed before fitting
                valid_mask = np.isfinite(self.y_observed[m])
                if not valid_mask.all():
                    # If there are NaNs, replace them with the worst observed valid value minus a penalty
                    # or a fixed penalty if no valid observations exist.
                    valid_vals = self.y_observed[m][valid_mask]
                    penalty = np.min(valid_vals) - 10.0 if len(valid_vals) > 0 else -999.0
                    self.y_observed[m][~valid_mask] = penalty
                    
                # We also need to fix NaNs in the surrogate's internal y_high array
                if self.surrogates[m].y_high is not None:
                    h_mask = np.isfinite(self.surrogates[m].y_high)
                    if not h_mask.all():
                        h_valid = self.surrogates[m].y_high[h_mask]
                        h_penalty = np.min(h_valid) - 10.0 if len(h_valid) > 0 else -999.0
                        self.surrogates[m].y_high[~h_mask] = h_penalty
                        
                # Only fit if we have enough valid data
                if self.surrogates[m].X_low is not None and len(self.surrogates[m].y_low) >= 2:
                    self.surrogates[m].fit()

    def get_gp_params(self) -> dict:
        """Returns serialisable GP hyperparameters for all surrogates."""
        return {m: self.surrogates[m].get_state() for m in self.metrics}

    def set_gp_params(self, params: dict) -> None:
        """Restores GP state from serialised dict."""
        for m, state in params.items():
            if m in self.surrogates:
                self.surrogates[m].set_state(state)

    def predict(self, X: np.ndarray, return_std: bool = True) -> Dict[str, Dict[str, np.ndarray]]:
        X = np.atleast_2d(X)
        results = {}
        for m in self.metrics:
            mu, std = self.surrogates[m].predict(X, return_std=True)
            results[m] = {'mean': mu, 'std': std}
        return results

    def initial_sampling(self, n_samples: int = 20) -> np.ndarray:
        """Simple Latin Hypercube Sampling (mockup)"""
        n_features = len(self.param_bounds)
        X = np.random.uniform(self.param_bounds[:, 0], self.param_bounds[:, 1], (n_samples, n_features))
        return X

    def suggest_next_sample(self, method: Optional[str] = None, xi: Optional[float] = None, weights: Optional[Dict[str, float]] = None, constraint_callback: Optional[Callable] = None, surrogate_overrides: Optional[Dict[str, Union[CoKrigingSurrogate, HighFidelitySurrogate]]] = None) -> np.ndarray:
        method = (method or self.acq_method).upper()
        best_objective = [np.inf]
        generation = [0]
        
        def objective(x):
            # Check external constraints first
            if constraint_callback and not constraint_callback(x):
                return 1e9 # Large penalty to steer optimizer away
                
            kwargs = {}
            total_acq = 0.0
            for m in self.metrics:
                surrogate = surrogate_overrides.get(m, self.surrogates[m]) if surrogate_overrides else self.surrogates[m]
                mu, std = surrogate.predict(x.reshape(1, -1))
                w = weights.get(m, 1.0) if weights else 1.0 
                best_fi = surrogate.best_high_fi
                
                if method in ['EI', 'PI'] and xi is not None:
                    # Scale xi by the observed standard deviation of this metric
                    # to keep exploration relative to the metric's range.
                    kwargs['xi'] = xi * surrogate.y_std_high

                if method != 'UCB':
                    a = ACQUISITION_FNS[method](mu, std, best_fi, **kwargs)
                else:
                    # FIXED: Pass kappa parameter to UCB acquisition function. Ensure kappa is not below 1.5.
                    kappa_val = 2.5
                    if xi is not None:
                        kappa_val = max(1.5, xi)
                    a = ACQUISITION_FNS[method](mu, std, kappa=kappa_val)
                total_acq += w * float(np.atleast_1d(a)[0])
            objective_value = -float(total_acq)
            best_objective[0] = min(best_objective[0], objective_value)
            return objective_value

        def report_progress(xk, convergence):
            generation[0] += 1
            logger.info(
                "Differential evolution generation %d: best acquisition=%.6g, convergence=%.3g",
                generation[0], -best_objective[0], convergence,
            )
            return False

        # Each objective eval calls predict on every metric; 29D + maxiter=200 is often
        # tens of minutes. Log each generation and locally polish the best candidate.
        res = differential_evolution(
            objective,
            self.param_bounds,
            maxiter=80,
            tol=1e-3,
            polish=True,
            seed=0,
            callback=report_progress,
        )
        logger.info(
            "Differential evolution finished: success=%s, generations=%d, evaluations=%d, "
            "best acquisition=%.6g, message=%s",
            res.success, res.nit, res.nfev, -res.fun, res.message,
        )
        candidate = np.clip(np.asarray(res.x, dtype=float), self.param_bounds[:, 0], self.param_bounds[:, 1])
        if constraint_callback is None or constraint_callback(candidate):
            return candidate

        rng = np.random.default_rng(0)
        max_fallback_samples = 4096
        for _ in range(max_fallback_samples):
            fallback_candidate = rng.uniform(
                self.param_bounds[:, 0],
                self.param_bounds[:, 1],
            )
            if constraint_callback(fallback_candidate):
                logger.warning(
                    "Acquisition result violated constraints; fallback sample selected after "
                    "the bounded uniform search."
                )
                return fallback_candidate

        raise RuntimeError(
            "No valid acquisition candidate found: every differential-evolution result "
            "and 4096 bounded uniform fallback samples were rejected by the constraint callback."
        )

    # ===========================================================================
    # Surrogate flatness diagnostics
    # ===========================================================================

    def diagnose_surrogate_flatness(
        self,
        baseline_x: np.ndarray,
        param_names: Optional[List[str]] = None,
        param_bounds: Optional[List[Tuple[float, float]]] = None,
        n_points: int = 40,
        ard_flag_multiplier: float = 10.0,
        csv_path: Optional[str] = None,
        _prev_pd_cache: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Run four surrogate-flatness diagnostic checks and log/print all results.

        Parameters
        ----------
        baseline_x : np.ndarray
            The anchor design vector for partial-dependence sweeps (typically the
            current best HF point or the campaign baseline).
        param_names : list of str, optional
            Names matching the columns of the design matrix. Defaults to
            self.param_names if set, otherwise generic labels.
        param_bounds : list of (low, high), optional
            Bounds per dimension. Defaults to self.param_bounds.
        n_points : int
            Grid resolution for the partial-dependence sweep (Check 1).
        ard_flag_multiplier : float
            Flag a lengthscale as suspiciously large when it exceeds
            ``ard_flag_multiplier * (bound_high - bound_low)``.
        csv_path : str or Path, optional
            If given, one summary row is appended to this CSV file.
        _prev_pd_cache : dict, optional
            Pass the return value of the previous call to this function to enable
            the bit-identity comparison (Check 1). On the first call, pass None.

        Returns
        -------
        dict mapping param_name -> np.ndarray of CLmax partial-dependence predictions
            (the current PD arrays; store this and pass it as ``_prev_pd_cache``
            on the next BO iteration).
        """
        import hashlib, csv as _csv
        from pathlib import Path as _Path

        pnames = param_names if param_names is not None else getattr(self, "param_names", None)
        pbounds = (
            [tuple(b) for b in param_bounds]
            if param_bounds is not None
            else (
                [tuple(b) for b in self.param_bounds.tolist()]
                if hasattr(self, "param_bounds")
                else None
            )
        )
        baseline_x = np.asarray(baseline_x, dtype=float)
        n_dims = len(baseline_x)

        if pnames is None:
            pnames = [f"param_{i}" for i in range(n_dims)]
        if pbounds is None:
            pbounds = [(0.0, 1.0)] * n_dims

        sep = "=" * 70
        logger.info(sep)
        logger.info("[DIAG] diagnose_surrogate_flatness() — START")
        logger.info(sep)

        # ------------------------------------------------------------------
        # CHECK 1 — Bit-identity of CLmax partial-dependence arrays
        # ------------------------------------------------------------------
        logger.info("[DIAG-1] Bit-identity check of CLmax partial-dependence arrays")
        current_pd: Dict[str, np.ndarray] = {}
        clmax_surrogate = self.surrogates.get("CLmax")

        if clmax_surrogate is None or not clmax_surrogate._fitted:
            logger.warning("[DIAG-1] CLmax surrogate not fitted — skipping PD check.")
        else:
            for i, p_name in enumerate(pnames):
                p_low, p_high = pbounds[i]
                sweep = np.linspace(p_low, p_high, n_points)
                X_sw = np.tile(baseline_x, (n_points, 1))
                X_sw[:, i] = sweep
                try:
                    preds = clmax_surrogate.predict(X_sw, return_std=False)[0]
                    current_pd[p_name] = preds
                except Exception as e:
                    logger.warning(f"[DIAG-1] predict failed for '{p_name}': {e}")
                    continue

                if _prev_pd_cache is not None and p_name in _prev_pd_cache:
                    prev = _prev_pd_cache[p_name]
                    exactly_equal = np.array_equal(preds, prev)
                    max_diff = float(np.max(np.abs(preds - prev)))
                    if exactly_equal:
                        logger.warning(
                            f"[DIAG-1] '{p_name}': ⚠️  EXACTLY EQUAL to previous iteration "
                            f"(stale/cached predictions suspected)."
                        )
                    else:
                        logger.info(
                            f"[DIAG-1] '{p_name}': differs from previous iter "
                            f"(max_abs_diff={max_diff:.6e}) — predictions are being recomputed."
                        )
                else:
                    logger.info(f"[DIAG-1] '{p_name}': no previous cache — first-run baseline recorded.")

        # ------------------------------------------------------------------
        # CHECK 2 — ARD lengthscale dump
        # ------------------------------------------------------------------
        logger.info(sep)
        logger.info("[DIAG-2] ARD lengthscale dump for all fitted GPs")
        param_ranges = np.array([b[1] - b[0] for b in pbounds], dtype=float)
        param_ranges = np.where(param_ranges < 1e-12, 1.0, param_ranges)

        for metric_name, surrogate in self.surrogates.items():
            if not surrogate._fitted:
                logger.info(f"[DIAG-2] [{metric_name}] not fitted — skipping.")
                continue
            ls_dict = surrogate.get_ard_lengthscales()
            for gp_label, ls in ls_dict.items():
                if ls is None:
                    logger.info(f"[DIAG-2] [{metric_name}][{gp_label}] no Matern/ARD kernel found.")
                    continue
                ls_arr = np.atleast_1d(ls)
                if len(ls_arr) != n_dims:
                    logger.info(
                        f"[DIAG-2] [{metric_name}][{gp_label}] "
                        f"lengthscale dim={len(ls_arr)} ≠ n_params={n_dims} — "
                        f"raw values: {ls_arr.tolist()}"
                    )
                    continue
                logger.info(f"[DIAG-2] [{metric_name}][{gp_label}] per-dimension ARD lengthscales:")
                for idx, (p_name, ls_val, p_range) in enumerate(
                    zip(pnames, ls_arr.tolist(), param_ranges.tolist())
                ):
                    threshold = ard_flag_multiplier * p_range
                    flag = "⚠️  LARGE (dim effectively zeroed out)" if ls_val > threshold else "ok"
                    logger.info(
                        f"  [{idx:2d}] {p_name:15s} ls={ls_val:.4f}  "
                        f"range={p_range:.4f}  threshold={threshold:.4f}  [{flag}]"
                    )

        # ------------------------------------------------------------------
        # CHECK 3 — Object identity / shared-state check
        # ------------------------------------------------------------------
        logger.info(sep)
        logger.info("[DIAG-3] Object identity & shared-state check")
        clmax_s = self.surrogates.get("CLmax")
        ld_s = self.surrogates.get("L_D_max")

        if clmax_s is None or ld_s is None:
            logger.warning("[DIAG-3] CLmax or L_D_max surrogate missing — skipping.")
        else:
            # Surrogate-level identity
            same_surrogate = clmax_s is ld_s
            logger.info(
                f"[DIAG-3] CLmax surrogate id={id(clmax_s)}  |  L_D_max surrogate id={id(ld_s)}  "
                f"| same object: {'⚠️  YES (BUG)' if same_surrogate else 'no ✓'}"
            )
            assert not same_surrogate, "CLmax and L_D_max share the same surrogate object!"

            # GP-level identity
            for gp_attr in ("gp_low", "gp_delta"):
                gp_cl = getattr(clmax_s, gp_attr, None)
                gp_ld = getattr(ld_s, gp_attr, None)
                if gp_cl is None and gp_ld is None:
                    continue
                same_gp = gp_cl is gp_ld
                logger.info(
                    f"[DIAG-3] {gp_attr}: CLmax id={id(gp_cl)}  L_D_max id={id(gp_ld)}  "
                    f"same object: {'⚠️  YES (BUG)' if same_gp else 'no ✓'}"
                )
                assert not same_gp, f"{gp_attr}: CLmax and L_D_max share the same GP object!"

                # Kernel-level identity
                k_cl = getattr(gp_cl, "kernel_", getattr(gp_cl, "kernel", None)) if gp_cl else None
                k_ld = getattr(gp_ld, "kernel_", getattr(gp_ld, "kernel", None)) if gp_ld else None
                same_kernel = (k_cl is k_ld) and k_cl is not None
                logger.info(
                    f"[DIAG-3] {gp_attr} kernel: CLmax id={id(k_cl)}  L_D_max id={id(k_ld)}  "
                    f"same object: {'⚠️  YES (BUG)' if same_kernel else 'no ✓'}"
                )
                assert not same_kernel, f"{gp_attr} kernel shared between CLmax and L_D_max GPs!"

            # Training-set hash check (was each GP actually re-fit on current data?)
            for label, surrogate in [("CLmax", clmax_s), ("L_D_max", ld_s)]:
                diag = surrogate.get_diagnostics()
                actual_n_low = surrogate.n_low
                actual_n_high = surrogate.n_high
                fit_n_low = diag["fit_n_low"]
                fit_n_high = diag["fit_n_high"]
                n_mismatch = (fit_n_low != actual_n_low) or (fit_n_high != actual_n_high)

                # Recompute current hash
                cur_hash_low = int(hash(surrogate.X_low.tobytes())) if surrogate.X_low is not None else None
                cur_hash_high = int(hash(surrogate.X_high.tobytes())) if surrogate.X_high is not None else None
                hash_mismatch_low = (cur_hash_low != diag["fit_X_low_hash"]) and cur_hash_low is not None
                hash_mismatch_high = (cur_hash_high != diag["fit_X_high_hash"]) and cur_hash_high is not None

                stale = n_mismatch or hash_mismatch_low or hash_mismatch_high
                logger.info(
                    f"[DIAG-3] [{label}] fitted on n_low={fit_n_low}/{actual_n_low}, "
                    f"n_high={fit_n_high}/{actual_n_high}  "
                    f"| X_low_hash match={'no ⚠️' if hash_mismatch_low else 'yes ✓'}  "
                    f"X_high_hash match={'no ⚠️' if hash_mismatch_high else 'yes ✓'}  "
                    f"| fit up-to-date: {'⚠️  NO (stale)' if stale else 'yes ✓'}"
                )

        # ------------------------------------------------------------------
        # CHECK 4 — HF training data coverage for key planform dims
        # ------------------------------------------------------------------
        logger.info(sep)
        logger.info("[DIAG-4] HF training data coverage for planform parameters")
        coverage_params = ["semi_span", "taper", "sweep"]
        if clmax_s is not None and clmax_s.X_high is not None and clmax_s.n_high > 0:
            X_hf = clmax_s.X_high
            logger.info(f"[DIAG-4] CLmax HF training points: {clmax_s.n_high}")
            for p_name in coverage_params:
                if p_name in pnames:
                    col = pnames.index(p_name)
                    col_vals = X_hf[:, col]
                    col_std = float(np.std(col_vals))
                    col_range = float(np.ptp(col_vals))
                    p_low, p_high = pbounds[col]
                    frac_of_total = col_range / max(p_high - p_low, 1e-12)
                    flag = " ⚠️  CONSTANT (no variation — BO stuck?)" if col_std < 1e-6 else ""
                    logger.info(
                        f"[DIAG-4]   {p_name:15s}  "
                        f"std={col_std:.5f}  range={col_range:.5f}  "
                        f"coverage={frac_of_total*100:.1f}% of param range{flag}"
                    )
                else:
                    logger.info(f"[DIAG-4]   '{p_name}' not found in param_names.")
        else:
            logger.info("[DIAG-4] CLmax surrogate has no HF training data yet.")

        logger.info(sep)
        logger.info("[DIAG] diagnose_surrogate_flatness() — END")
        logger.info(sep)

        # ------------------------------------------------------------------
        # Optional CSV append — one row per (metric, gp_label) per call
        # ------------------------------------------------------------------
        if csv_path is not None:
            try:
                csv_path = _Path(csv_path)
                file_exists = csv_path.exists()
                headers = [
                    "metric", "gp_label",
                    "fit_n_low", "fit_n_high",
                    "fit_X_low_hash", "fit_X_high_hash",
                    "cokriging_active", "rho",
                ] + [f"ls_{p}" for p in pnames]

                with open(csv_path, mode="a", newline="") as f:
                    writer = _csv.writer(f)
                    if not file_exists:
                        writer.writerow(headers)
                    for metric_name, surrogate in self.surrogates.items():
                        if not surrogate._fitted:
                            continue
                        diag = surrogate.get_diagnostics()
                        ls_dict = surrogate.get_ard_lengthscales()
                        for gp_label, ls in ls_dict.items():
                            ls_vals = (
                                np.atleast_1d(ls).tolist()
                                if ls is not None and len(np.atleast_1d(ls)) == n_dims
                                else [None] * n_dims
                            )
                            row = [
                                metric_name, gp_label,
                                diag["fit_n_low"], diag["fit_n_high"],
                                diag["fit_X_low_hash"], diag["fit_X_high_hash"],
                                diag["cokriging_active"], diag["rho"],
                            ] + ls_vals
                            writer.writerow(row)
                logger.info(f"[DIAG] Appended flatness diagnostics to {csv_path}")
            except Exception as csv_err:
                logger.error(f"[DIAG] Failed to write flatness diagnostics CSV: {csv_err}")

        return current_pd

    def pareto_front(self, primary_metrics: List[str] = ['CLmax', 'L_D_max']) -> Tuple[np.ndarray, np.ndarray]:
        if self.X_observed is None: return np.empty((0, len(self.param_bounds))), np.empty((0,))
        Y = np.column_stack([self.y_observed[m] for m in primary_metrics])
        idx = non_dominated_sort(Y)[0]
        return self.X_observed[idx], Y[idx]

    def plot_pareto_front(self, primary_metrics: List[str] = ['CLmax', 'L_D_max'], show: bool = True, save_path: Optional[str] = None) -> None:
        if self.X_observed is None or len(self.X_observed) < 1:
            print("No high-fidelity observations to plot.")
            return

        X_p, Y_p = self.pareto_front(primary_metrics)
        Y_all = np.column_stack([self.y_observed[m] for m in primary_metrics])

        plt.figure(figsize=(10, 6))
        plt.scatter(Y_all[:, 0], Y_all[:, 1], color='gray', alpha=0.5, label='All Observations')
        plt.scatter(Y_p[:, 0], Y_p[:, 1], color='red', marker='*', s=100, label='Pareto Front')
        
        plt.xlabel(primary_metrics[0])
        plt.ylabel(primary_metrics[1])
        plt.title('Multi-objective Optimization: Pareto Front')
        plt.legend()
        plt.grid(True)
        
        if save_path: plt.savefig(save_path)
        if show: plt.show()
        else: plt.close()


# ===========================================================================
# Sanity test — simulates the monotone-regression scenario from the checkpoint
# described in the diagnostic context (10 HF points, CLmax 1.62 → 1.10).
# Run directly:  python -m modules.CFD_machine_learning
# ===========================================================================

if __name__ == "__main__":
    import sys
    import logging as _logging
    _logging.basicConfig(level=_logging.WARNING,
                         format="%(levelname)s: %(message)s",
                         stream=sys.stdout)

    print("=" * 60)
    print("CFD_machine_learning.py — sanity tests")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Helper: build a tiny mock MultiFidelityCampaign-like object that
    # exercises check_regression() without needing OpenFOAM / AVL.
    # ------------------------------------------------------------------
    class _MockCampaign:
        """Minimal stub that replicates _hf_history and check_regression."""
        def __init__(self):
            self._hf_history = []

        def check_regression(self, window: int = 4, cl_drop_threshold: float = 0.15) -> bool:
            if len(self._hf_history) < window + 1:
                return False
            prior = self._hf_history[:-window]
            recent = self._hf_history[-window:]
            latest = recent[-1]
            best_ld = max((h["L_D_max"] for h in prior if "L_D_max" in h and h["L_D_max"] is not None), default=-1e9)
            best_cl = max((h["CLmax"] for h in prior if "CLmax" in h and h["CLmax"] is not None), default=-1e9)
            latest_cl = latest.get("CLmax", 0.0)
            latest_ld = latest.get("L_D_max", 0.0)
            if latest_ld >= best_ld and latest_cl >= best_cl:
                return False
            ld_regressed = all(h.get("L_D_max", 0.0) < best_ld for h in recent)
            cl_regressed = all(h.get("CLmax", 0.0) < best_cl for h in recent)
            cl_severe_drop = (best_cl > 0) and ((best_cl - latest_cl) / best_cl > cl_drop_threshold)
            return ld_regressed or cl_regressed or cl_severe_drop

    # ------------------------------------------------------------------
    # TEST 1: check_regression() with monotonically declining CLmax & L/D
    # Scenario from checkpoint: 10 HF iters, CLmax 1.62 → 1.10
    # ------------------------------------------------------------------
    print("\n[TEST 1] check_regression() — monotone regression scenario")
    clmax_values = [1.62, 1.55, 1.48, 1.40, 1.35, 1.30, 1.22, 1.18, 1.14, 1.10]
    ld_values    = [13.15, 12.80, 12.40, 12.00, 11.70, 11.40, 11.20, 11.10, 11.00, 10.94]

    mock = _MockCampaign()
    for i, (cl, ld) in enumerate(zip(clmax_values, ld_values)):
        mock._hf_history.append({"CLmax": cl, "L_D_max": ld, "iter": i + 1})

    result = mock.check_regression(window=4)
    # Expected: True — both CLmax and L/D degraded
    assert result is True, f"FAIL: check_regression should return True, got {result}"
    print("  PASS: check_regression() == True (both CLmax and L/D degradation detected)")

    # ------------------------------------------------------------------
    # TEST 2: check_regression() returns False when insufficient history
    # ------------------------------------------------------------------
    print("\n[TEST 2] check_regression() — insufficient history")
    mock2 = _MockCampaign()
    for i, (cl, ld) in enumerate(zip(clmax_values[:4], ld_values[:4])):
        mock2._hf_history.append({"CLmax": cl, "L_D_max": ld, "iter": i + 1})
    result2 = mock2.check_regression(window=4)
    assert result2 is False, f"FAIL: check_regression should return False (only 4 points), got {result2}"
    print("  PASS: check_regression() == False (< window+1 points)")

    # ------------------------------------------------------------------
    # TEST 3: check_regression() returns False when recent iters improved
    # ------------------------------------------------------------------
    print("\n[TEST 3] check_regression() — last iter improved")
    mock3 = _MockCampaign()
    improving_cl = clmax_values[:9] + [1.70]  # last iter is a new record
    improving_ld = ld_values[:9] + [14.0]
    for i in range(10):
        mock3._hf_history.append({"CLmax": improving_cl[i], "L_D_max": improving_ld[i], "iter": i + 1})
    result3 = mock3.check_regression(window=4)
    assert result3 is False, f"FAIL: check_regression should return False (last iter improved), got {result3}"
    print("  PASS: check_regression() == False (last iter improved)")

    # ------------------------------------------------------------------
    # TEST 3b: check_regression() catches severe CLmax drop even if L/D oscillates
    # ------------------------------------------------------------------
    print("\n[TEST 3b] check_regression() — severe CLmax drop (>15%) with noisy L/D")
    mock3b = _MockCampaign()
    # Baseline best CLmax=1.60, L/D=12.0. Later CL drops to 1.30 (>18% drop), L/D has a slight bounce
    cl_noisy = [1.60, 1.58, 1.55, 1.50, 1.48, 1.45, 1.30, 1.32]
    ld_noisy = [12.0, 11.8, 11.5, 11.2, 12.1, 11.0, 11.9, 11.8]
    for i in range(len(cl_noisy)):
        mock3b._hf_history.append({"CLmax": cl_noisy[i], "L_D_max": ld_noisy[i], "iter": i + 1})
    result3b = mock3b.check_regression(window=4)
    assert result3b is True, f"FAIL: check_regression should catch severe CLmax drop, got {result3b}"
    print("  PASS: check_regression() == True (caught >15% CLmax drop despite noisy L/D)")

    # ------------------------------------------------------------------
    # TEST 4: CoKrigingSurrogate — rho grid range and reg constant
    # ------------------------------------------------------------------
    print("\n[TEST 4] CoKrigingSurrogate — class constants")
    s = CoKrigingSurrogate("CLmax")
    assert s.RHO_GRID_LO == 0.01,  f"FAIL: RHO_GRID_LO={s.RHO_GRID_LO}"
    assert s.RHO_GRID_HI == 50.0,  f"FAIL: RHO_GRID_HI={s.RHO_GRID_HI}"
    assert s.RHO_GRID_N  == 50,    f"FAIL: RHO_GRID_N={s.RHO_GRID_N}"
    assert s.RHO_REG_STRENGTH == 2.0, f"FAIL: RHO_REG_STRENGTH={s.RHO_REG_STRENGTH}"
    print(f"  PASS: RHO_GRID=[{s.RHO_GRID_LO}, {s.RHO_GRID_HI}], n={s.RHO_GRID_N}, REG={s.RHO_REG_STRENGTH}")

    # ------------------------------------------------------------------
    # TEST 5: get_kernel_diagnostics() structure after fit
    # ------------------------------------------------------------------
    print("\n[TEST 5] get_kernel_diagnostics() — structure after fit")
    rng = np.random.default_rng(42)
    n_lf, n_hf, n_dim = 30, 8, 3
    X_lf = rng.uniform(0, 1, (n_lf, n_dim))
    y_lf = np.sin(X_lf[:, 0]) + 0.1 * rng.normal(size=n_lf)
    X_hf = rng.uniform(0, 1, (n_hf, n_dim))
    y_hf = np.sin(X_hf[:, 0]) + 0.05 * rng.normal(size=n_hf)

    s5 = CoKrigingSurrogate("CLmax_test")
    s5.add_low_fidelity(X_lf, y_lf)
    s5.add_high_fidelity(X_hf, y_hf)
    s5.fit()

    kd = s5.get_kernel_diagnostics()
    assert isinstance(kd, dict), "FAIL: get_kernel_diagnostics did not return dict"
    assert "gp_low" in kd and "gp_delta" in kd, "FAIL: missing gp_low or gp_delta keys"
    for key in ("gp_low", "gp_delta"):
        if kd[key] is not None:
            for entry in kd[key]:
                for field in ("dim", "label", "theta", "bound_lo", "bound_hi",
                              "saturated_lo", "saturated_hi"):
                    assert field in entry, f"FAIL: missing field '{field}' in {key} diagnostics"
    print(f"  PASS: get_kernel_diagnostics() returned valid labeled structure")
    print(f"  gp_low dims: {len(kd['gp_low']) if kd['gp_low'] else 'N/A'}, "
          f"gp_delta dims: {len(kd['gp_delta']) if kd['gp_delta'] else 'N/A'}")

    # ------------------------------------------------------------------
    # TEST 6: get_state / set_state backward compatibility
    # ------------------------------------------------------------------
    print("\n[TEST 6] get_state/set_state — new fields and backward compat")
    s6 = CoKrigingSurrogate("LD_test")
    s6.add_low_fidelity(X_lf, y_lf)
    s6.fit()
    state6 = s6.get_state()
    assert "rho_reg_strength"  in state6, "FAIL: rho_reg_strength missing from state"
    assert "gp_ls_bounds_low"  in state6, "FAIL: gp_ls_bounds_low missing from state"
    assert "gp_ls_bounds_delta" in state6, "FAIL: gp_ls_bounds_delta missing from state"

    # Simulate old checkpoint (missing new fields) → should use class defaults
    old_state = {k: v for k, v in state6.items()
                 if k not in ("rho_reg_strength", "gp_ls_bounds_low", "gp_ls_bounds_delta")}
    s6b = CoKrigingSurrogate("LD_test_restore")
    s6b.set_state(old_state)
    assert s6b._rho_reg_strength == CoKrigingSurrogate.RHO_REG_STRENGTH, \
        "FAIL: backward compat for rho_reg_strength failed"
    assert s6b._gp_ls_bounds_low   == CoKrigingSurrogate.GP_LS_BOUNDS_LOW, \
        "FAIL: backward compat for gp_ls_bounds_low failed"
    assert s6b._gp_ls_bounds_delta == CoKrigingSurrogate.GP_LS_BOUNDS_DELTA, \
        "FAIL: backward compat for gp_ls_bounds_delta failed"
    print("  PASS: new state fields serialised/restored correctly")
    print("  PASS: old checkpoints (missing new fields) use class defaults")

    print("\n" + "=" * 60)
    print("All sanity tests PASSED.")
    print("=" * 60)
