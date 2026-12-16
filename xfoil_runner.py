"""
xfoil_runner.py
===============
Headless XFoil runner with robust polar parsing and stall detection.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from binary_paths import BinaryResolutionError, resolve_xfoil_path

logger = logging.getLogger(__name__)


@dataclass
class XFoilResult:
    """Container for section polar and stall information."""

    polar: pd.DataFrame
    cl_max: float
    aoa_stall: float
    stall_detected: bool
    converged: bool


class XFoilRunner:
    """Runs XFoil in batch mode for a NACA 4-digit section."""

    def __init__(self, binary_path: str = "xfoil", timeout_sec: int = 30):
        self.binary_path = binary_path
        self.timeout_sec = timeout_sec

    def run_naca_polar(
        self,
        naca_code: str,
        reynolds: float,
        aoa_start: float,
        aoa_stop: float,
        aoa_step: float,
    ) -> XFoilResult:
        """
        Run XFoil and return parsed polar + stall detection.

        Non-convergence is treated as stall onset and never raises.
        """
        logger.info(
            "    XFoil run: NACA%s Re=%.0f AoA[%.1f, %.1f, %.2f]",
            naca_code, reynolds, aoa_start, aoa_stop, aoa_step
        )
        try:
            resolved_xfoil_path = resolve_xfoil_path(self.binary_path)
        except BinaryResolutionError as exc:
            logger.warning(str(exc))
            return XFoilResult(
                polar=pd.DataFrame(columns=["AoA", "Cl", "Cd", "Cm"]),
                cl_max=0.0,
                aoa_stall=aoa_start,
                stall_detected=True,
                converged=False,
            )
        with tempfile.TemporaryDirectory(prefix="xfoil_") as td:
            work_dir = Path(td)
            polar_path = work_dir / "polar.txt"
            script_path = work_dir / "xfoil.in"

            script_lines = [
                f"NACA {naca_code}",
                "PANE",
                "OPER",
                f"VISC {float(reynolds):.1f}",
                "ITER 150",
                f"PACC",
                str(polar_path),
                "",
                f"ASEQ {aoa_start:.4f} {aoa_stop:.4f} {aoa_step:.4f}",
                "PACC",
                "",
                "QUIT",
            ]
            script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")

            converged = True
            try:
                with open(script_path, "r", encoding="utf-8") as script_in:
                    subprocess.run(
                        [resolved_xfoil_path],
                        stdin=script_in,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        cwd=work_dir,
                        timeout=self.timeout_sec,
                        check=False,
                    )
            except subprocess.TimeoutExpired:
                logger.warning("XFoil timed out for NACA %s", naca_code)
                converged = False
            except FileNotFoundError:
                logger.warning("XFoil binary not found: %s", self.binary_path)
                converged = False
            except Exception as exc:
                logger.warning("XFoil failed for NACA %s: %s", naca_code, exc)
                converged = False

            polar_df = self._parse_polar_file(polar_path)
            if polar_df.empty:
                return XFoilResult(
                    polar=polar_df,
                    cl_max=0.0,
                    aoa_stall=aoa_start,
                    stall_detected=True,
                    converged=False,
                )

            cl_max = float(polar_df["Cl"].max())
            stall_aoa, stall_detected = self._detect_stall_from_polar(
                polar_df, aoa_stop=aoa_stop, converged=converged
            )
            result = XFoilResult(
                polar=polar_df,
                cl_max=cl_max,
                aoa_stall=stall_aoa,
                stall_detected=stall_detected,
                converged=converged,
            )
            logger.info(
                "    XFoil result: NACA%s points=%d converged=%s cl_max=%.3f stall_aoa=%.2f detected=%s",
                naca_code, len(polar_df), converged, cl_max, stall_aoa, stall_detected
            )
            return result

    @staticmethod
    def _parse_polar_file(polar_path: Path) -> pd.DataFrame:
        """Parse XFoil polar file into columns: AoA, Cl, Cd, Cm."""
        if not polar_path.exists():
            return pd.DataFrame(columns=["AoA", "Cl", "Cd", "Cm"])

        rows = []
        for line in polar_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "alpha" in s.lower():
                continue
            parts = s.split()
            if len(parts) < 5:
                continue
            try:
                aoa = float(parts[0])
                cl = float(parts[1])
                cd = float(parts[2])
                cm = float(parts[4])  # XFoil standard: alpha Cl Cd CDp Cm ...
                rows.append((aoa, cl, cd, cm))
            except ValueError:
                continue

        if not rows:
            return pd.DataFrame(columns=["AoA", "Cl", "Cd", "Cm"])

        df = pd.DataFrame(rows, columns=["AoA", "Cl", "Cd", "Cm"]).sort_values("AoA").reset_index(drop=True)
        return df

    @staticmethod
    def _detect_stall_from_polar(
        polar_df: pd.DataFrame, aoa_stop: float, converged: bool
    ) -> tuple[float, bool]:
        """
        Stall logic:
        1) first AoA where Cl drops after reaching peak
        2) non-convergence => treat as stall onset
        """
        cl_vals = polar_df["Cl"].to_numpy(dtype=float)
        aoa_vals = polar_df["AoA"].to_numpy(dtype=float)
        peak_idx = int(np.argmax(cl_vals))
        peak_cl = cl_vals[peak_idx]

        for i in range(peak_idx + 1, len(cl_vals)):
            if cl_vals[i] < peak_cl - 1e-3:
                return float(aoa_vals[i]), True

        if not converged or len(polar_df) < 3 or aoa_vals[-1] < aoa_stop - 0.25:
            return float(aoa_vals[-1]), True
        return float(aoa_vals[min(peak_idx, len(aoa_vals) - 1)]), False
