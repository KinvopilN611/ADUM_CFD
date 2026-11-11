import numpy as np
import math

def calculate_richardson(n_fine, val_fine, n_medium, val_medium, n_coarse, val_coarse, dimension=2):
    """
    Calculates the Order of Convergence (p), Grid Convergence Index (GCI), and 
    Richardson Extrapolated value using solutions from three grids.
    
    Implements the procedure by Celik et al. (ASME J. Fluids Eng. 2008).
    
    Args:
        n_fine (array-like): Number of cells in the fine mesh (N1)
        val_fine (array-like): Result value for fine mesh (f1)
        n_medium (array-like): Number of cells in the medium mesh (N2)
        val_medium (array-like): Result value for medium mesh (f2)
        n_coarse (array-like): Number of cells in the coarse mesh (N3)
        val_coarse (array-like): Result value for coarse mesh (f3)
        dimension (int): Problem dimension. Default 2.
        
    Returns:
        dict: Metics including 'p', 'gci_fine', 'gci_medium', 'extrapolated', 
              'convergence_ratio' (R), 'convergence_type'.
    """
    # 1. Convert to numpy arrays & Type handling
    # We use '1' for fine everywhere to match Celik notation (1=fine, 2=med, 3=coarse)
    n1 = np.asarray(n_fine, dtype=float)
    f1 = np.asarray(val_fine, dtype=float)
    n2 = np.asarray(n_medium, dtype=float)
    f2 = np.asarray(val_medium, dtype=float)
    n3 = np.asarray(n_coarse, dtype=float)
    f3 = np.asarray(val_coarse, dtype=float)
    
    # 2. Grid Steps & Refinement Ratios
    # h = (1/N)^(1/d) or similar measure. r = h_coarse / h_fine
    # r21 = h2 / h1 = (N1 / N2)^(1/d)
    r21 = (n1 / n2) ** (1.0 / dimension)
    r32 = (n2 / n3) ** (1.0 / dimension)
    
    # 3. Abs Errors
    epsilon21 = f2 - f1
    epsilon32 = f3 - f2
    
    # 4. Convergence Ratio R
    with np.errstate(divide='ignore', invalid='ignore'):
        R = epsilon21 / epsilon32 
        
        # Disable grid convergence detection - user wants ALL values
        is_grid_converged = np.zeros_like(R, dtype=bool)  # Never mark as converged
        
        # Classify Convergence
        is_monotonic = (R > 0) & (R < 1)
        is_oscillatory = (R < 0)
        is_divergent = (R > 1) 
        # is_converged (Exact 0) subsumed by is_grid_converged with tolerance
        
    # Initialize result arrays with NaNs (Strict Policy)
    result_shape = epsilon21.shape
    p = np.full(result_shape, np.nan, dtype=float)
    extrap = np.full(result_shape, np.nan, dtype=float)
    gci_fine = np.full(result_shape, np.nan, dtype=float)
    gci_medium = np.full(result_shape, np.nan, dtype=float)
    alpha = np.full(result_shape, np.nan, dtype=float)

    # 5. Iterative Solver for p (Celik method) - Only for Monotonic AND NOT Grid Converged
    # Equation: p = 1/ln(r21) * | ln|eps32/eps21| + q(p) |
    # ...
    
    # Ensure r21 and r32 are broadcastable arrays for indexing
    if r21.ndim == 0 and epsilon21.ndim > 0:
        r21 = np.full_like(epsilon21, r21)
        r32 = np.full_like(epsilon21, r32)

    # We only process indices that are Monotonic and NOT Grid Converged
    valid_idx = np.where(is_monotonic & (~is_grid_converged))
    
    if len(valid_idx[0]) > 0:
        # Extract subset for calculation
        eps21_v = epsilon21[valid_idx]
        eps32_v = epsilon32[valid_idx]
        r21_v = r21[valid_idx]
        r32_v = r32[valid_idx]
        f1_v = f1[valid_idx]
        
        s = np.sign(eps32_v / eps21_v)
        s[s == 0] = 1 
        
        # Initial Guess
        p_v = np.abs(np.log(np.abs(eps32_v / eps21_v)) / np.log(r21_v))
        
        # Iteration with tolerance
        for _ in range(20):
            p_old = p_v.copy()
            try:
                term_inner = (r21_v**p_v - s) / (r32_v**p_v - s)
                term_inner = np.abs(term_inner) # Safety
                q = np.log(term_inner)
                p_v = (1.0 / np.log(r21_v)) * np.abs(np.log(np.abs(eps32_v / eps21_v)) + q)
            except:
                break 
            
            if np.max(np.abs(p_v - p_old)) < 1e-4:
                break
        
        # Always compute extrapolation and GCI (even for high p - user wants to see all values)
        phi_ext_v = f1_v - eps21_v / (r21_v**p_v - 1)
        
        # Normalization
        Fs = 1.25
        norm_v = np.abs(f1_v)
        zero_mask = norm_v < 1e-12
        norm_v[zero_mask] = np.abs(phi_ext_v[zero_mask])
        
        # GCI (NaN will propagate from p_v where invalid)
        gci_f_v = (Fs * np.abs(eps21_v) / (r21_v**p_v - 1)) / norm_v * 100.0
        
        norm_v2 = np.abs(f2[valid_idx])
        zero_mask2 = norm_v2 < 1e-12
        norm_v2[zero_mask2] = np.abs(phi_ext_v[zero_mask2])
        gci_m_v = (Fs * np.abs(eps32_v) / (r32_v**p_v - 1)) / norm_v2 * 100.0
        
        # Asymptotic Range
        alpha_v = gci_m_v / (gci_f_v * r21_v**p_v)
        
        # Assign results (including high p values - no restrictions)
        p[valid_idx] = p_v
        extrap[valid_idx] = phi_ext_v
        gci_fine[valid_idx] = gci_f_v
        gci_medium[valid_idx] = gci_m_v
        alpha[valid_idx] = alpha_v


    # Broadcasting safe type array
    conv_type = np.full(epsilon21.shape, "Monotonic", dtype=object)
    conv_type[is_oscillatory] = "Separated / Unsteady"
    conv_type[is_divergent] = "Non-asymptotic"
    conv_type[is_grid_converged] = "Grid Converged" # Add new label
    
    # Check Refinement Consistency on valid (or all?)
    with np.errstate(invalid='ignore'):
         r_diff = np.abs(r21 - r32) / r21
         inconsistent_r = r_diff > 0.1

    return {
        "p": p,
        "extrapolated": extrap,
        "gci_fine": gci_fine,
        "gci_medium": gci_medium,
        "alpha": alpha,
        "r21": r21,
        "r32": r32,
        "R": R,
        "convergence_type": conv_type
    }

def generate_gci_report(n_fine, val_fine, n_medium, val_medium, n_coarse, val_coarse, dimension=2):
    """
    Generates a full Grid Convergence Index (GCI) report for a SINGLE point.
    Wraps calculate_richardson and formats output.
    """
    # Scalar wrapper
    res = calculate_richardson([n_fine], [val_fine], [n_medium], [val_medium], [n_coarse], [val_coarse], dimension)
    
    # Extract scalars [0]
    p = res['p'][0]
    extrap = res['extrapolated'][0]
    gci_f = res['gci_fine'][0]
    gci_m = res['gci_medium'][0]
    alpha = res['alpha'][0]
    r21 = res['r21'][0]
    R = res['R'][0]
    ctype = res['convergence_type'][0]
    
    # Handle Convergence Report Logic
    if ctype == "Grid Converged":
        return {
            "data": {k: v[0] for k, v in res.items()},
            "markdown": f"""
### Grid Convergence Index (GCI) Report

**Input Data**
*   **Fine Grid**: $N_1 = {int(n_fine)}$, $f_1 = {val_fine:.6f}$
*   **Medium Grid**: $N_2 = {int(n_medium)}$, $f_2 = {val_medium:.6f}$
*   **Coarse Grid**: $N_3 = {int(n_coarse)}$, $f_3 = {val_coarse:.6f}$

**Convergence Status**
*   **Type**: {ctype}
*   **Message**: Solution is grid converged. Richardson extrapolation not required/applicable.
"""
        }
        
    if np.isnan(p) or ctype == "Non-asymptotic":
        err_msg = f"Grid Convergence Issue: {ctype} behavior detected (R={R:.4f}). Standard Richardson Extrapolation requires Monotonic convergence."
        return {"error": err_msg}
        
    def fmt(val, prec=6):
        return f"{val:.{prec}f}"
        
    md = f"""
### Grid Convergence Index (GCI) Report

**Input Data**
*   **Fine Grid**: $N_1 = {int(n_fine)}$, $f_1 = {fmt(val_fine)}$
*   **Medium Grid**: $N_2 = {int(n_medium)}$, $f_2 = {fmt(val_medium)}$
*   **Coarse Grid**: $N_3 = {int(n_coarse)}$, $f_3 = {fmt(val_coarse)}$

**Convergence Status**
*   **Type**: {ctype} (Ratio $R = {fmt(R, 4)}$)
*   *Monotonic convergence ($0 < R < 1$) is required for valid GCI.*

**Computed Metrics**
*   **Refinement Ratio** ($r_{{21}}$): {fmt(r21, 4)}
*   **Order of Accuracy (p)**: {fmt(p, 4)}
*   **Extrapolated Value** ($f_{{exact}}$): {fmt(extrap, 6)}

**Convergence Indices**
*   **GCI (Fine)**: {fmt(gci_f, 4)}%
*   **GCI (Medium)**: {fmt(gci_m, 4)}%

**Asymptotic Range Check**
*   **Ratio ($GCI_{{23}} / r^p GCI_{{12}}$)**: {fmt(alpha, 4)}
    *   *Ideal value is 1.0.*
    """
    
    if ctype == "Separated / Unsteady":
        md += "\n\n> [!WARNING]\n> **Separated / Unsteady Flow Detected.** The computed GCI and Extrapolated values may be unreliable. Consider transient simulation or finer grids."

    return {
        "data": {k: v[0] for k, v in res.items()}, # Unpack arrays
        "markdown": md
    }
