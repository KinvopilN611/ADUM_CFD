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
from scipy.optimize import differential_evolution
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
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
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
FIDELITY_LOW  = 0   # XFLR5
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

    def __init__(self, metric_name: str,
                 noise_low: float = 1e-3,
                 noise_high: float = 1e-4):
        self.metric_name = metric_name
        self.noise_low   = noise_low
        self.noise_high  = noise_high

        # Scalers
        self.x_scaler = StandardScaler()
        self.y_scaler_low  = StandardScaler()
        self.y_scaler_high = StandardScaler()

        # Low-fidelity GP (f_low)
        kernel_low = (
            C(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.ones(1), length_scale_bounds=(1e-3, 1e3), nu=2.5)
            + WhiteKernel(noise_level=noise_low, noise_level_bounds=(1e-6, 1e-1))
        )
        self.gp_low = GaussianProcessRegressor(
            kernel=kernel_low, n_restarts_optimizer=5,
            normalize_y=False, alpha=0.0
        )

        # Scale factor rho
        self.rho: float = 1.0

        # Discrepancy GP (delta = f_high - rho * f_low)
        kernel_delta = (
            C(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.ones(1), length_scale_bounds=(1e-3, 1e3), nu=2.5)
            + WhiteKernel(noise_level=noise_high, noise_level_bounds=(1e-8, 1e-2))
        )
        self.gp_delta = GaussianProcessRegressor(
            kernel=kernel_delta, n_restarts_optimizer=5,
            normalize_y=False, alpha=0.0
        )

        # Raw data stores
        self.X_low:  Optional[np.ndarray] = None
        self.y_low:  Optional[np.ndarray] = None
        self.X_high: Optional[np.ndarray] = None
        self.y_high: Optional[np.ndarray] = None

        self._fitted = False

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
        if self.X_low is None or len(self.y_low) < 2:
            # Not enough data for a full GP fit yet
            return

        self.x_scaler.fit(self.X_low)
        X_low_s = self.x_scaler.transform(self.X_low)
        y_low_s = self.y_scaler_low.fit_transform(self.y_low.reshape(-1, 1)).ravel()

        n_feat = X_low_s.shape[1]
        for gp in (self.gp_low, self.gp_delta):
            gp.kernel.k1.k2.length_scale = np.ones(n_feat)
            gp.kernel.k1.k2.length_scale_bounds = [(1e-3, 1e3)] * n_feat

        self.gp_low.fit(X_low_s, y_low_s)

        if self.X_high is not None and len(self.y_high) >= 2:
            X_high_s = self.x_scaler.transform(self.X_high)
            mu_low_at_high_s, _ = self.gp_low.predict(X_high_s, return_std=True)
            mu_low_orig = self.y_scaler_low.inverse_transform(mu_low_at_high_s.reshape(-1, 1)).ravel()

            self.rho = float(np.dot(mu_low_orig, self.y_high) / (np.dot(mu_low_orig, mu_low_orig) + 1e-12))
            self.rho = np.clip(self.rho, 0.1, 10.0)

            residuals = self.y_high - self.rho * mu_low_orig
            y_res_s = self.y_scaler_high.fit_transform(residuals.reshape(-1, 1)).ravel()
            self.gp_delta.fit(X_high_s, y_res_s)
            self._fitted = True
        else:
            self._fitted = True

    def predict(self, X: np.ndarray, return_std: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if not self._fitted:
            X = np.atleast_2d(X)
            return np.zeros(X.shape[0]), (np.ones(X.shape[0]) if return_std else None)

        X = np.atleast_2d(X)
        X_s = self.x_scaler.transform(X)

        mu_low_s, std_low_s = self.gp_low.predict(X_s, return_std=True)
        mu_low = self.y_scaler_low.inverse_transform(mu_low_s.reshape(-1, 1)).ravel()
        std_low = std_low_s * self.y_scaler_low.scale_[0]

        if self.X_high is not None and len(self.y_high) >= 2:
            mu_delta_s, std_delta_s = self.gp_delta.predict(X_s, return_std=True)
            mu_delta = self.y_scaler_high.inverse_transform(mu_delta_s.reshape(-1, 1)).ravel()
            std_delta = std_delta_s * self.y_scaler_high.scale_[0]

            mu  = self.rho * mu_low  + mu_delta
            var = (self.rho * std_low) ** 2 + std_delta ** 2
            std = np.sqrt(np.maximum(var, 0.0))
        else:
            mu  = self.rho * mu_low
            std = self.rho * std_low

        return mu, (std if return_std else None)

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

def _acquisition_EI(mu: np.ndarray, sigma: np.ndarray, f_best: float, xi: float = 0.01) -> np.ndarray:
    sigma = np.maximum(sigma, 1e-9)
    Z = (mu - f_best - xi) / sigma
    return (mu - f_best - xi) * norm.cdf(Z) + sigma * norm.pdf(Z)

def _acquisition_PI(mu: np.ndarray, sigma: np.ndarray, f_best: float, xi: float = 0.01) -> np.ndarray:
    sigma = np.maximum(sigma, 1e-9)
    Z = (mu - f_best - xi) / sigma
    return norm.cdf(Z)

def _acquisition_UCB(mu: np.ndarray, sigma: np.ndarray, kappa: float = 2.576) -> np.ndarray:
    return mu + kappa * sigma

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

class WingOptimizer:
    METRICS_DEFAULT = ['CLmax', 'L_D_max', 'alpha_stall', 'CL0', 'Cm_cruise']

    def __init__(self, param_bounds: List[Tuple[float, float]], param_names: List[str], metrics: Optional[List[str]] = None, acq_method: str = 'EI'):
        self.param_bounds = np.array(param_bounds)
        self.param_names  = param_names
        self.metrics      = metrics or self.METRICS_DEFAULT
        self.acq_method   = acq_method.upper()
        self.surrogates   = {m: CoKrigingSurrogate(m) for m in self.metrics}
        self._observations: List[Observation] = []
        self.X_observed: Optional[np.ndarray] = None
        self.y_observed: Dict[str, np.ndarray] = {m: np.array([]) for m in self.metrics}

    def add_observations(self, X: np.ndarray, y: Dict[str, np.ndarray], fidelity: int = FIDELITY_HIGH) -> None:
        X = np.atleast_2d(X)
        for i in range(X.shape[0]):
            yi = {m: float(y[m][i]) for m in self.metrics}
            self._observations.append(Observation(X[i], yi, fidelity))
            for m in self.metrics:
                if fidelity == FIDELITY_LOW: self.surrogates[m].add_low_fidelity(X[[i]], np.atleast_1d(y[m][i]))
                else: self.surrogates[m].add_high_fidelity(X[[i]], np.atleast_1d(y[m][i]))
        for m in self.metrics: self.surrogates[m].fit()
        if fidelity == FIDELITY_HIGH:
            self.X_observed = X if self.X_observed is None else np.vstack([self.X_observed, X])
            for m in self.metrics: self.y_observed[m] = np.concatenate([self.y_observed[m], np.atleast_1d(y[m])])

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

    def suggest_next_sample(self, method: Optional[str] = None, weights: Optional[Dict[str, float]] = None, constraint_callback: Optional[Callable] = None) -> np.ndarray:
        method = (method or self.acq_method).upper()
        
        def objective(x):
            # Check external constraints first
            if constraint_callback and not constraint_callback(x):
                return 1e9 # Large penalty to steer optimizer away
                
            total_acq = 0.0
            for m in self.metrics:
                mu, std = self.surrogates[m].predict(x.reshape(1, -1))
                w = weights.get(m, 1.0) if weights else 1.0
                best_fi = self.surrogates[m].best_high_fi
                
                if method != 'UCB':
                    a = ACQUISITION_FNS[method](mu, std, best_fi)
                else:
                    a = ACQUISITION_FNS[method](mu, std)
                total_acq += w * float(np.atleast_1d(a)[0])
            return -float(total_acq)
        # Each objective eval calls predict on every metric; 29D + maxiter=200 is often
        # tens of minutes of silence. Keep iterations moderate; polish=False skips extra L-BFGS-B.
        res = differential_evolution(
            objective,
            self.param_bounds,
            maxiter=80,
            tol=1e-3,
            polish=False,
            seed=0,
        )
        return res.x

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
