"""
lf_evaluator.py
===============
Coupled low-fidelity evaluator: XFoil sections + AVL wing sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import logging

from avl_integration.avl_runner import AVLRunner
from xflr5_integration.parametric_wing import ParametricWing
from xfoil_runner import XFoilRunner, XFoilResult

logger = logging.getLogger(__name__)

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
        """Evaluate one wing and extract usable pre-stall performance."""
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
        alphas = np.array(avl_polar.get("alpha", []))
        cls = np.array(avl_polar.get("cl", []))

        # Because AVL is inviscid, it cannot inherently predict stall.
        # It will often continue calculating lift until the sweep limit.
        # If the peak CL is located at the sweep limit, it means AVL failed 
        # to observe a genuine stall, so we substitute a conservative XFoil proxy.
        avl_sweep_max = 20.0
        
        if len(cls) > 0:
            max_idx = np.argmax(cls)
            stall_aoa = float(alphas[max_idx])
            stall_detected = True
            
            if abs(stall_aoa - avl_sweep_max) < 0.1:
                # AVL hit the ceiling. Use XFoil proxy if available.
                if root_sec.cl_max is not None and tip_sec.cl_max is not None:
                    proxy_clmax = min(root_sec.cl_max, tip_sec.cl_max)
                    val_cl = proxy_clmax
                    logger.warning(f"  AVL stall not detected before sweep limit ({avl_sweep_max} deg). Using XFoil proxy CLmax={proxy_clmax:.4f} for surrogate training.")
                else:
                    # Both XFoil and AVL failed to find a valid CLmax
                    val_cl = None
                    logger.warning(f"  AVL stall not detected before sweep limit ({avl_sweep_max} deg) and XFoil failed to converge. LF CLmax is None.")
            else:
                val_cl = cls[max_idx]
                logger.info(f"  Stall source: AVL polar peak (AoA={stall_aoa:.2f}, CL={val_cl:.3f})")
        else:
            stall_aoa = 15.0
            stall_detected = False
            val_cl = None

        eval_aoa = max(0.0, float(stall_aoa) - float(self.xfoil_config.margin_deg))
        cl, cd = self._sample_polar_at_alpha(avl_polar, eval_aoa)
        
        # Determine L/D and sanitize purely inviscid results
        if cl is None or cd is None or cd <= 0:
            cl_ld = float(avl_res.get("CLmax", 0.0))
            if cd is None or cd <= 0:
                cd_ld = max(1e-4, cl_ld / max(float(avl_res.get("L_D_max", 1.0)), 1e-4))
            else:
                cd_ld = cd
            raw_ld = cl_ld / cd_ld
        else:
            raw_ld = cl / cd
            
        if raw_ld > AVL_LD_MAX_PHYSICAL:
            logger.warning(f"  AVL L/D={raw_ld:.1f} exceeds physical bound ({AVL_LD_MAX_PHYSICAL}). Excluding L/D from surrogate training for this design.")
            final_ld = None
        else:
            final_ld = float(raw_ld)
            
        # Use our safe val_cl logic if it exists, otherwise fallback to eval_aoa sample
        final_cl = float(val_cl) if val_cl is not None else (float(cl) if cl is not None else None)
        final_cd = float(cd) if cd is not None else 0.0

        # Determine xfoil_stall_aoa
        root_stall = root_sec.aoa_stall if root_sec.converged and root_sec.stall_detected and root_sec.aoa_stall is not None else None
        tip_stall = tip_sec.aoa_stall if tip_sec.converged and tip_sec.stall_detected and tip_sec.aoa_stall is not None else None
        
        if root_stall is not None and tip_stall is not None:
            xfoil_stall_aoa = float(min(root_stall, tip_stall))
        elif root_stall is not None:
            xfoil_stall_aoa = float(root_stall)
        elif tip_stall is not None:
            xfoil_stall_aoa = float(tip_stall)
        else:
            xfoil_stall_aoa = 15.0

        return LFResult(
            CL=final_cl,
            CD=final_cd,
            CL_CD=final_ld,
            stall_aoa=float(stall_aoa),
            stall_detected=stall_detected,
            unconverged=not stall_detected,
            avl_polar=avl_polar,
            section_results={"root": root_sec, "tip": tip_sec},
            xfoil_stall_aoa=xfoil_stall_aoa,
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
        if alpha_target <= alphas.min():
            idx = int(np.argmin(alphas))
            return float(cls[idx]), float(cds[idx])
        if alpha_target >= alphas.max():
            idx = int(np.argmax(alphas))
            return float(cls[idx]), float(cds[idx])
        cl = float(np.interp(alpha_target, alphas, cls))
        cd = float(np.interp(alpha_target, alphas, cds))
        return cl, cd
