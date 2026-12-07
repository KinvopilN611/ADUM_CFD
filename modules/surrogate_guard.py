"""Leave-one-out model selection for the L/D acquisition surrogate."""

import copy
from dataclasses import dataclass
from typing import Optional, Tuple, TYPE_CHECKING, Union

import numpy as np
from scipy.stats import spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    from CFD_machine_learning import CoKrigingSurrogate


GUARD_IMPROVEMENT_MARGIN = 0.05


class HighFidelitySurrogate:
    """HF-only GP with the same LF Matérn kernel family and bounds."""

    def __init__(self, x: np.ndarray, y: np.ndarray, template: "CoKrigingSurrogate"):
        self.x_scaler = StandardScaler().fit(x)
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(
                length_scale=np.ones(x.shape[1]),
                length_scale_bounds=template._gp_ls_bounds_low,
                nu=2.5,
            )
            + WhiteKernel(
                noise_level=template.noise_low,
                noise_level_bounds=(1e-6, 1e-1),
            )
        )
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=template.gp_low.n_restarts_optimizer,
            normalize_y=True,
            alpha=0.0,
            random_state=0,
        )
        self.gp.fit(self.x_scaler.transform(x), y)
        self.best_high_fi = float(np.max(y))
        self.y_std_high = float(np.std(y)) if len(y) >= 2 else 1.0

    def predict(self, x: np.ndarray, return_std: bool = True):
        return self.gp.predict(self.x_scaler.transform(np.atleast_2d(x)), return_std=return_std)


@dataclass(frozen=True)
class GuardDecision:
    surrogate_used: str
    cokriging_loo_rmse: Optional[float]
    hf_only_loo_rmse: Optional[float]
    spearman_lf_hf: Optional[float]
    rho: float
    reason: str


def select_surrogate(
    template: "CoKrigingSurrogate",
    margin: float = GUARD_IMPROVEMENT_MARGIN,
    lf_at_hf: Optional[np.ndarray] = None,
) -> Tuple[Union["CoKrigingSurrogate", HighFidelitySurrogate], GuardDecision]:
    """Compare refitted held-out predictions without modifying the trained template."""
    if not 0.0 <= margin < 1.0:
        raise ValueError("Guard improvement margin must be in [0, 1).")
    x = template.X_high
    y = template.y_high
    n = template.n_high
    if n < template.MIN_HF_FOR_COKRIGING:
        return template, GuardDecision("lf", None, None, None, float(template.rho), "below_hf_gate")
    if x is None or y is None or not template._fitted or not template.cokriging_active:
        raise ValueError("Guard requires a fitted co-kriging surrogate with HF observations.")

    hf_model = HighFidelitySurrogate(x, y, template)
    if lf_at_hf is None:
        low_scaled = template.gp_low.predict(template.x_scaler.transform(x))
        low = template.y_scaler_low.inverse_transform(low_scaled.reshape(-1, 1)).ravel()
    else:
        low = np.asarray(lf_at_hf, dtype=float).reshape(-1)
        if len(low) != n:
            raise ValueError("LF values at HF sites must match the HF observations.")
    correlation = float(spearmanr(low, y).statistic)
    correlation = correlation if np.isfinite(correlation) else None
    if n == template.MIN_HF_FOR_COKRIGING:
        return hf_model, GuardDecision(
            "hf_only", None, None, correlation, float(template.rho),
            "loo_training_below_cokriging_gate",
        )

    co_predictions = np.empty(n)
    hf_predictions = np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        fold = copy.deepcopy(template)
        fold.X_high = x[keep].copy()
        fold.y_high = y[keep].copy()
        fold.fit()
        if not fold.cokriging_active:
            raise RuntimeError("LOO co-kriging fit unexpectedly fell below the HF gate.")
        co_predictions[i] = fold.predict(x[i:i + 1])[0][0]
        fold_hf = HighFidelitySurrogate(x[keep], y[keep], template)
        hf_predictions[i] = fold_hf.predict(x[i:i + 1])[0][0]
    co_rmse = float(np.sqrt(np.mean((co_predictions - y) ** 2)))
    hf_rmse = float(np.sqrt(np.mean((hf_predictions - y) ** 2)))
    use_co = hf_rmse > 0.0 and co_rmse <= (1.0 - margin) * hf_rmse
    return (template if use_co else hf_model), GuardDecision(
        "cokriging" if use_co else "hf_only",
        co_rmse,
        hf_rmse,
        correlation,
        float(template.rho),
        "loo_comparison",
    )
