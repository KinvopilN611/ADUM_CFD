"""
lf_evaluator.py
===============
Coupled low-fidelity evaluator: XFoil sections + AVL wing sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import math

import numpy as np
import logging

from avl_integration.avl_runner import AVLRunner
from xflr5_integration.parametric_wing import ParametricWing
from xfoil_runner import XFoilRunner, XFoilResult

logger = logging.getLogger(__name__)


def ld_from_forces(cl: Optional[float], cd: Optional[float]) -> Optional[float]:
    """Return a finite positive Cl/Cd value, or None for invalid forces."""
    if cl is None or cd is None:
        return None
    try:
        cl_value = float(cl)
        cd_value = float(cd)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(cl_value) or not math.isfinite(cd_value):
        return None
    if cd_value <= 0.0:
        return None
    ld = cl_value / cd_value
    return float(ld) if math.isfinite(ld) else None

AVL_LD_MAX_PHYSICAL = 40.0

@dataclass
class XFoilConfig:
    """Configuration for XFoil stall-aware section analysis."""

    binary_path: str = r"C:\Users\Uporabnik\Downloads\XFOIL6.99\xfoil.exe"
    reynolds: float = 500000.0
    aoa_start: float = -2.0
    aoa_stop: float = 20.0
    aoa_step: float = 0.5
    margin_deg: float = 1.0
    timeout_sec: int = 30
    objective_aoa_deg: float = 4.0


@dataclass
class LFResult:
    """Low-fidelity coupled evaluation output."""

    CL: Optional[float]
    CD: Optional[float]
    CL_CD: Optional[float]
    stall_aoa: float
    stall_detected: bool
    unconverged: bool
    avl_polar: Dict[str, list]
    section_results: Dict[str, XFoilResult]
    xfoil_stall_aoa: float


class LowFidelityEvaluator:
    """
    Coupled low-fidelity evaluator:
    XFoil root/tip polars -> AVL sweep -> spanwise stall mapping.
    """

    def __init__(self, avl_runner: AVLRunner, xfoil_config: Optional[XFoilConfig] = None):
        self.avl_runner = avl_runner
        self.xfoil_config = xfoil_config or XFoilConfig()
        self.xfoil_runner = XFoilRunner(
            binary_path=self.xfoil_config.binary_path,
            timeout_sec=self.xfoil_config.timeout_sec,
        )

    def evaluate(self, wing: ParametricWing, v_inf: float = 20.0) -> Optional[LFResult]:
        """Evaluate one wing at the configured fixed AoA."""
        if v_inf <= 0:
            raise ValueError("v_inf must be > 0")
        root_naca, tip_naca = self._extract_naca_codes_from_wing(wing)
        logger.info("  XFoil sections: root=NACA%s tip=NACA%s", root_naca, tip_naca)
        root_sec = self.xfoil_runner.run_naca_polar(
            root_naca,
            reynolds=self.xfoil_config.reynolds,
            aoa_start=self.xfoil_config.aoa_start,
            aoa_stop=self.xfoil_config.aoa_stop,
            aoa_step=self.xfoil_config.aoa_step,
        )
        tip_sec = self.xfoil_runner.run_naca_polar(
            tip_naca,
            reynolds=self.xfoil_config.reynolds,
            aoa_start=self.xfoil_config.aoa_start,
            aoa_stop=self.xfoil_config.aoa_stop,
            aoa_step=self.xfoil_config.aoa_step,
        )
        logger.info(
            "  XFoil root: converged=%s cl_max=%.3f stall_aoa=%.2f detected=%s | tip: converged=%s cl_max=%.3f stall_aoa=%.2f detected=%s",
            root_sec.converged, root_sec.cl_max, root_sec.aoa_stall, root_sec.stall_detected,
            tip_sec.converged, tip_sec.cl_max, tip_sec.aoa_stall, tip_sec.stall_detected
        )

        avl_res = self.avl_runner.analyze(
            wing,
            v_inf=v_inf,
            alpha_start=0.0,
            alpha_end=20.0,
            alpha_step=1.0,
        )
        if not avl_res or "polar" not in avl_res:
            return None

        avl_polar = avl_res["polar"]
        objective_aoa = float(self.xfoil_config.objective_aoa_deg)
        cl, cd = self._sample_polar_at_alpha(avl_polar, objective_aoa)
        final_cl = float(cl) if cl is not None else None
        final_cd = float(cd) if cd is not None else None
        final_ld = ld_from_forces(final_cl, final_cd)
        valid = final_ld is not None
        if not valid:
            logger.warning(
                "  LF objective invalid at AoA=%.2f deg: CL=%s CD=%s",
                objective_aoa,
                final_cl,
                final_cd,
            )
            return LFResult(
                CL=None,
                CD=final_cd,
                CL_CD=None,
                stall_aoa=objective_aoa,
                stall_detected=False,
                unconverged=True,
                avl_polar=avl_polar,
                section_results={"root": root_sec, "tip": tip_sec},
                xfoil_stall_aoa=objective_aoa,
            )

        return LFResult(
            CL=final_cl,
            CD=final_cd,
            CL_CD=final_ld,
            stall_aoa=objective_aoa,
            stall_detected=True,
            unconverged=False,
            avl_polar=avl_polar,
            section_results={"root": root_sec, "tip": tip_sec},
            xfoil_stall_aoa=objective_aoa,
        )

    @staticmethod
    def _extract_naca_codes_from_wing(wing: ParametricWing) -> Tuple[str, str]:
        """Extract root/tip NACA strings from NACA4 airfoil sections."""
        root = wing.airfoil_root
        tip = wing.airfoil_tip
        if root is None or tip is None:
            return "0012", "0012"

        def naca_code(af) -> str:
            m = int(round(max(0.0, min(0.09, float(getattr(af, "m", 0.0)))) * 100))
            p = int(round(max(0.0, min(0.9, float(getattr(af, "p", 0.0)))) * 10))
            t = int(round(max(0.01, min(0.40, float(getattr(af, "t", 0.12)))) * 100))
            return f"{m}{p}{t:02d}"

        return naca_code(root), naca_code(tip)



    @staticmethod
    def _sample_polar_at_alpha(avl_polar: Dict[str, list], alpha_target: float) -> Tuple[Optional[float], Optional[float]]:
        """Linearly interpolate CL/CD at requested AoA."""
        alphas = np.asarray(avl_polar.get("alpha", []), dtype=float)
        cls = np.asarray(avl_polar.get("cl", []), dtype=float)
        cds = np.asarray(avl_polar.get("cd", []), dtype=float)
        if alphas.size < 2 or cls.size != alphas.size or cds.size != alphas.size:
            return None, None
        valid = np.isfinite(alphas) & np.isfinite(cls) & np.isfinite(cds)
        if np.count_nonzero(valid) < 2:
            return None, None
        alphas = alphas[valid]
        cls = cls[valid]
        cds = cds[valid]
        if alpha_target <= alphas.min():
            idx = int(np.argmin(alphas))
            return float(cls[idx]), float(cds[idx])
        if alpha_target >= alphas.max():
            idx = int(np.argmax(alphas))
            return float(cls[idx]), float(cds[idx])
        cl = float(np.interp(alpha_target, alphas, cls))
        cd = float(np.interp(alpha_target, alphas, cds))
        return cl, cd
