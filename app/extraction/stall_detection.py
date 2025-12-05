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

def detect_stall(alpha, CL, CD=None, window=3, eps_frac=0.01,
                 slope_thr=-0.01, sustain=2, agree_deg=1.0):
    """
    Detect stall angle based on CL vs Alpha curve.
    
    Args:
        alpha (array-like): Angle of attack values.
        CL (array-like): Lift coefficient values.
        CD (array-like): Drag coefficient values (optional, unused in this logic but kept for signature).
        window (int): Smoothing window size.
        eps_frac (float): Fraction of max CL for peak drop detection.
        slope_thr (float): Slope threshold for collapse detection.
        sustain (int): Number of points slope must be below threshold.
        agree_deg (float): Degrees within which peak and slope methods must agree.
        
    Returns:
        float or None: The detected stall angle, or None if not found.
    """
    # Ensure inputs are numpy arrays
    alpha = np.array(alpha)
    CL = np.array(CL)
    
    # 1) Smooth
    CLs = smooth(CL, window)

    # 2) Derivatives (central differences)
    dCL = central_diff(alpha, CLs)
    d2CL = second_diff(alpha, CLs)

    # 3) Peak method
    peak_idx = None
    # Iterate from 1 to len-2 to check neighbors
    for i in range(1, len(CLs)-1):
        if CLs[i] > CLs[i-1] and CLs[i] > CLs[i+1]:
            # Check if drop is significant
            if CLs[i+1] < CLs[i] - eps_frac * np.max(CLs):
                peak_idx = i
                break

    # 4) Slope collapse method
    slope_idx = None
    # Need enough points for sustain
    if len(dCL) > sustain:
        for i in range(1, len(dCL)-sustain):
            if all(dCL[i+j] < slope_thr for j in range(sustain)):
                slope_idx = i
                break

    # 5) Curvature confirmation near candidate
    def curvature_ok(idx):
        # Check if curvature is high (top 25 percentile)
        return abs(d2CL[idx]) > np.percentile(np.abs(d2CL), 75)

    candidates = []
    if peak_idx is not None and curvature_ok(peak_idx):
        candidates.append(peak_idx)
    if slope_idx is not None and curvature_ok(slope_idx):
        candidates.append(slope_idx)

    if not candidates:
        return None  # no stall detected robustly

    # 6) Fuse decisions
    # Default: pick the one with lower alpha (earlier stall)
    stall_idx = min(candidates, key=lambda k: alpha[k])
    
    # If both exist and agree within agree_deg, pick earliest
    if peak_idx is not None and slope_idx is not None:
        if abs(alpha[peak_idx] - alpha[slope_idx]) <= agree_deg:
            stall_idx = min(peak_idx, slope_idx)

    return alpha[stall_idx]