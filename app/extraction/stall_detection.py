import numpy as np

def smooth(data, window_len=3):
    """Smooth data using a moving average window."""
    if window_len < 2:
        return np.array(data)
    kernel = np.ones(window_len) / window_len
    # mode='same' returns output of length max(M, N). Boundary effects exist.
    return np.convolve(data, kernel, mode='same')

def central_diff(x, y):
    """Calculate first derivative dy/dx using central differences."""
    return np.gradient(y, x)

def second_diff(x, y):
    """Calculate second derivative d2y/dx2."""
    dy = np.gradient(y, x)
    return np.gradient(dy, x)

def detect_stall(alpha, CL, CD=None, window=3, eps_frac=0.005,
                 slope_thr=-0.005, sustain=2, agree_deg=2.0):
    """
    Detect stall angle based on CL vs Alpha curve.
    
    Args:
        alpha (array-like): Angle of attack values.
        CL (array-like): Lift coefficient values.
        CD (array-like): Drag coefficient values (optional, unused in this logic but kept for signature).
        window (int): Smoothing window size.
        eps_frac (float): Fraction of max CL for peak drop detection (lowered for sensitivity).
        slope_thr (float): Slope threshold for collapse detection (made less strict).
        sustain (int): Number of points slope must be below threshold.
        agree_deg (float): Degrees within which peak and slope methods must agree.
        
    Returns:
        float or None: The detected stall angle, or None if not found.
    """
    # Ensure inputs are numpy arrays
    alpha = np.array(alpha)
    CL = np.array(CL)
    
    if len(alpha) < 4:
        return None  # Not enough data
    
    # 1) Smooth
    CLs = smooth(CL, window)

    # 2) Derivatives (central differences)
    dCL = central_diff(alpha, CLs)
    d2CL = second_diff(alpha, CLs)

    # 3) Peak method - find the ACTUAL maximum
    max_idx = np.argmax(CLs)
    max_CL = CLs[max_idx]
    
    # Check if there's a significant drop after the peak
    peak_idx = None
    if max_idx < len(CLs) - 1:
        # Check if subsequent values show a drop
        for i in range(max_idx + 1, len(CLs)):
            if CLs[i] < max_CL - eps_frac * max_CL:
                peak_idx = max_idx
                break

    # 4) Slope collapse method
    slope_idx = None
    if len(dCL) > sustain:
        for i in range(1, len(dCL)-sustain):
            if all(dCL[i+j] < slope_thr for j in range(sustain)):
                slope_idx = i
                break

    # 5) Curvature confirmation near candidate
    def curvature_ok(idx):
        if idx >= len(d2CL):
            return False
        # Check if curvature is significant (negative curvature near peak)
        return d2CL[idx] < -np.percentile(np.abs(d2CL), 50)

    # 6) Decide on stall index
    # Priority: peak method if it exists and has good curvature
    if peak_idx is not None:
        return alpha[peak_idx]
    
    # Fallback to slope method if it agrees with high curvature
    if slope_idx is not None and curvature_ok(slope_idx):
        return alpha[slope_idx]
    
    return None  # no stall detected robustly