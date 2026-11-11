"""
stall_detector.py
=================
Adaptive XFoil-guided bisection stall detection.
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple, Optional, List

logger = logging.getLogger(__name__)

def find_stall_bracket_coarse(xfoil_stall_aoa: float, step: float = 2.0, max_aoa: float = 22.0) -> Tuple[float, float]:
    """
    Generate an initial 2-point bracket for bisection search based on an XFoil stall estimate.
    """
    lower = max(6.0, xfoil_stall_aoa - step)
    upper = min(max_aoa, xfoil_stall_aoa)
    
    # Ensure lower isn't pushed above upper if clamping happens weirdly
    if lower >= upper:
        lower = max(6.0, upper - step)
        
    return (float(lower), float(upper))

def bisect_stall_aoa(cl_lower: float, cl_upper: float, aoa_lower: float, aoa_upper: float, tolerance: float = 0.5) -> Optional[float]:
    """
    Return the next bisection AoA, or None if stall is not confirmed in bracket, 
    or the converged midpoint if within tolerance.
    """
    logger.debug(f"bisect_stall_aoa: bracket=[{aoa_lower:.2f}, {aoa_upper:.2f}] CLs=[{cl_lower:.4f}, {cl_upper:.4f}]")
    
    if cl_upper >= cl_lower:
        logger.debug("bisect_stall_aoa: CL_upper >= CL_lower. Stall not inside bracket.")
        return None
        
    mid_aoa = (aoa_lower + aoa_upper) / 2.0
    
    if (aoa_upper - aoa_lower) <= tolerance:
        logger.debug(f"bisect_stall_aoa: bracket tight enough <= {tolerance}. Converged to {mid_aoa:.2f}")
        return float(mid_aoa)
        
    return float(mid_aoa)

def extract_clmax_bisection(polar_history: List[Tuple[float, float, float, float]]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Extracts the peak CL (CLmax), the AoA at which it occurs (alpha_clmax),
    and the max aerodynamic efficiency (L/D max) from a chronological polar history.
    
    polar_history is a list of (aoa, cl, cd, cm).
    Skips None values.
    Finds the AoA just *before* CL first drops.
    """
    valid_points = []
    
    import math
    for (a, cl, cd, cm) in polar_history:
        if cl is not None and cd is not None and not math.isnan(cl) and not math.isnan(cd):
            valid_points.append((float(a), float(cl), float(cd)))
            
    if len(valid_points) < 2:
        logger.error("extract_clmax_bisection: Less than 2 valid points returned. Cannot extract peak.")
        return None, None, None
        
    # L/D max
    ld_max = max(cl / cd if cd > 0 else 1e-9 for a, cl, cd in valid_points)
    
    # Sort valid points by AoA chronologically isn't what was asked, but the prompt says:
    # "Finds the AoA just before CL first drops — this is alpha_clmax"
    # To do this safely over an unordered history of bisections, we should sort by AoA first.
    # Bisection explores interior points, so the chronological history jumps around in AoA.
    # But wait! The prompt says "Finds the AoA just before CL first drops — this is alpha_clmax"
    # A true stall curve going up then down should be analyzed sorted by AoA.
    sorted_points = sorted(valid_points, key=lambda x: x[0])
    
    cl_max = sorted_points[0][1]
    alpha_clmax = sorted_points[0][0]
    
    for i in range(1, len(sorted_points)):
        prev_cl = sorted_points[i-1][1]
        curr_cl = sorted_points[i][1]
        
        if curr_cl < prev_cl:
            # First drop detected! Peak was the previous point.
            cl_max = prev_cl
            alpha_clmax = sorted_points[i-1][0]
            break
        else:
            # Still climbing
            cl_max = curr_cl
            alpha_clmax = sorted_points[i][0]

    return cl_max, alpha_clmax, ld_max
