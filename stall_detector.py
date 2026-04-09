"""
stall_detector.py
=================
Replaced the adaptive XFoil/AVL stall detection with a pure mathematical
quadratic interpolation of the high-fidelity OpenFOAM polar.
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple, Optional

import numpy as np

logger = logging.getLogger(__name__)

def extract_clmax_from_polar(polar_dict: Dict[float, Dict]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Extracts the peak CL (CLmax), the AoA at which it occurs (alpha_clmax),
    and the maximum aerodynamic efficiency (L/D max) from a fixed polar.
    
    Fits a quadratic curve to the provided points. If the curve is unrealistic 
    (opens upward or peaks outside the acceptable domain), falls back to the max
    discrete point sampled.
    
    Args:
        polar_dict: Dict mapping AoA to result dicts e.g. {8.0: {'cl': 1.1, 'cd': 0.05...}}
                    Failed OpenFOAM runs should be represented as None.
                    
    Returns:
        (cl_max, alpha_clmax, ld_max)
    """
    valid_angles = []
    valid_cls = []
    valid_cds = []
    
    for a, res in sorted(polar_dict.items()):
        if res is not None and res.get('cl') is not None and res.get('cd') is not None:
            valid_angles.append(float(a))
            valid_cls.append(float(res['cl']))
            valid_cds.append(float(res['cd']))
            
    if len(valid_angles) < 3:
        logger.error("extract_clmax_from_polar: Less than 3 valid points returned. Cannot extract peak.")
        return None, None, None
        
    angles = np.array(valid_angles)
    cls = np.array(valid_cls)
    cds = np.array(valid_cds)
    
    # max L/D is discretely selected from the valid points, not tracked via fit
    lds = cls / np.where(cds > 0, cds, 1e-9)
    ld_max = float(np.max(lds))
    
    # Quadratic fit: CL = a*alpha^2 + b*alpha + c
    coeffs = np.polyfit(angles, cls, 2)
    a, b, c = coeffs
    
    cl_max_fallback = float(np.max(cls))
    fallback_alpha = float(angles[np.argmax(cls)])
    
    # Check 1: Analytical peak of parabola (a must be negative for a downward opening peak)
    if a >= 0:
        logger.warning(f"extract_clmax: Parabola opens upward (a={a:.4f}). Falling back to discrete max CL.")
        return cl_max_fallback, fallback_alpha, ld_max
        
    alpha_peak = -b / (2 * a)
    min_a, max_a = np.min(angles), np.max(angles)
    
    # Check 2: The peak must not unreasonably extrapolate past the endpoints
    if not (min_a - 2.0 <= alpha_peak <= max_a + 2.0):
        logger.warning(f"extract_clmax: Peak {alpha_peak:.2f} deg out of bounds [{min_a-2.0:.1f}, {max_a+2.0:.1f}]. Polar data: {list(zip(angles, cls))}. Falling back to max sample.")
        return cl_max_fallback, fallback_alpha, ld_max
        
    cl_peak = float(a * alpha_peak**2 + b * alpha_peak + c)
    
    # Check 3: If the fit predicts a peak lower than discrete max, the fit is poor.
    if cl_peak < cl_max_fallback:
        logger.warning(f"extract_clmax: Fitted peak ({cl_peak:.3f}) is lower than discrete max ({cl_max_fallback:.3f}). Falling back.")
        return cl_max_fallback, fallback_alpha, ld_max
        
    return cl_peak, float(alpha_peak), ld_max
