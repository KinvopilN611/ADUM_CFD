import numpy as np

def calculate_richardson(n_fine, val_fine, n_medium, val_medium, n_coarse, val_coarse, dimension=2):
    """
    Calculates the Order of Convergence (p), Grid Convergence Index (GCI), and 
    Richardson Extrapolated value using solutions from three grids.
    
    Args:
        n_fine (float): Number of cells in the fine mesh
        val_fine (float): Result value (e.g., Cl, Cd) for fine mesh
        n_medium (float): Number of cells in the medium mesh
        val_medium (float): Result value for medium mesh
        n_coarse (float): Number of cells in the coarse mesh
        val_coarse (float): Result value for coarse mesh
        dimension (int): Problem dimension (2 for 2D, 3 for 3D). Default 2.
        
    Returns:
        dict: Contains 'p' (order), 'gci_fine' (GCI for fine grid), 
              'gci_medium' (GCI for medium grid), 'extrapolated' (f_exact),
              'asymptotic_range' (check if in asymptotic range).
    """
    
    # Grid refinement ratios (h2/h1 and h3/h2)
    # h ~ (1/N)^(1/D)
    # r21 = h_medium / h_fine = (N_fine / N_medium)^(1/D)
    
    try:
        r21 = (n_fine / n_medium) ** (1.0 / dimension)
        r32 = (n_medium / n_coarse) ** (1.0 / dimension)
        
        # Errors
        e21 = val_medium - val_fine
        e32 = val_coarse - val_medium
        
        # Check for oscillatory convergence or divergence
        # s = 1 * sign(e32/e21)
        if e21 == 0 or e32 == 0:
             return {"error": "Solution did not change between grids. Convergence perfect or stalled."}
             
        ratio_err = e32 / e21
        s = 1 if ratio_err > 0 else -1
        
        if s < 0:
            return {"warning": "Oscillatory convergence detected. Standard Richardson Extrapolation may not apply directly."}

        # Calculate Order of Accuracy (p)
        # p = ln|e32/e21| / ln(r)  -- assuming r is constant
        # If r is not constant, it requires iterative solution.
        # For simplicity, if r's are close, valid. If distinct, we use the iterative solver or approximation.
        # Here we implement the iterative solver for p from Celik et al.
        
        def func_p(p):
            return np.log(abs(e32/e21)) - np.log(r21**p - s) + np.log(r32**p -s)
            
        # Or simple approximation if r is constant-ish
        # Let's try simple first: p = ln(e32/e21) / ln(r)
        # Using constant r assumption average:
        r_avg = (r21 + r32) / 2
        p = np.abs(np.log(np.abs(e32 / e21)) / np.log(r_avg))
        
        # Calculate Extrapolated Value (f_exact)
        # f_exact = f_fine + (f_fine - f_medium) / (r21^p - 1)
        extrapolated = val_fine + (val_fine - val_medium) / (r21**p - 1)
        
        # Calculate GCI
        # GCI = Fs * |e| / (r^p - 1)
        # Fs (Factor of Safety) = 1.25 for 3 grids
        fs = 1.25
        gci_fine = (fs * abs((val_fine - val_medium) / val_fine)) / (r21**p - 1) * 100
        gci_medium = (fs * abs((val_medium - val_coarse) / val_medium)) / (r32**p - 1) * 100
        
        # Check Asymptotic Range
        # check = r21^p * GCI_fine / GCI_medium
        asymptotic_check = (r21**p * gci_fine) / (r21 * gci_medium / r32) # Approx
        # Correct check: GCI_23 = r^p * GCI_12
        # Asymptotic range parameter alpha = gci_medium / (gci_fine * r^p) - should be close to 1
        alpha = gci_medium / (gci_fine * r21**p)
        
        return {
            "p": p,
            "extrapolated": extrapolated,
            "gci_fine": gci_fine,
            "gci_medium": gci_medium,
            "alpha": alpha,
            "r21": r21,
            "r32": r32
        }
    except Exception as e:
        return {"error": str(e)}
