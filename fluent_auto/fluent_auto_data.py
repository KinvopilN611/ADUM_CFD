import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit

# Default geometry constants (used for AR calculations)
DEFAULT_CHORD = 0.4  # meters
DEFAULT_AREA = 0.3878871  # square meters
DEFAULT_AR = DEFAULT_AREA / (DEFAULT_CHORD ** 2)  # aspect ratio

# -------------------------
# Helper math / fits
# -------------------------
def quadratic(CL, CD0, k):
    """Quadratic drag polar: CD = CD0 + k * CL^2"""
    return CD0 + k * CL**2


def fit_lift_curve(aoa_deg, CL, use_fraction=0.8):
    """Fit linear lift curve (pre‑stall region).

    Finds a linear region up to `use_fraction` of max CL and returns:
    - slope (per degree)
    - slope (per radian)
    - zero‑lift AoA (alpha0)
    - order (sorted index array)
    - mask of points used for the fit
    """
    aoa = np.asarray(aoa_deg)
    cl = np.asarray(CL)

    # Sort by AoA
    order = np.argsort(aoa)
    aoa = aoa[order]
    cl = cl[order]

    CLmax = np.nanmax(cl)
    cutoff = use_fraction * CLmax

    # Use points up to cutoff
    mask = cl <= cutoff

    # If too few points, fallback to whole dataset
    if np.sum(mask) < 3:
        mask = np.ones_like(cl, dtype=bool)

    # Linear fit: CL = a * AoA + b
    slope, intercept, r_val, p_val, stderr = stats.linregress(aoa[mask], cl[mask])
    if abs(slope) < 1e-12:
        alpha0 = np.nan
    else:
        alpha0 = -intercept / slope

    return slope, slope * 180.0 / math.pi, alpha0, order, mask


def fit_drag_polar(CL, CD):
    """Fit quadratic drag polar using `quadratic` model."""
    CL = np.asarray(CL)
    CD = np.asarray(CD)
    # initial guess for CD0 and k
    p0 = [np.min(CD[np.isfinite(CD)]), 0.03]
    popt, pcov = curve_fit(quadratic, CL, CD, p0=p0)
    CD0, k = popt
    return CD0, k, pcov

# -------------------------
# Load input (CSV or raw .frp)
# -------------------------
def load_data(path: Path):
    txt = path.suffix.lower()
    if txt == ".csv":
        df = pd.read_csv(path)
    else:
        # Try extracting AoA, CL, CD from a raw Fluent force report (.txt/.frp)
        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        rows = []
        current_aoa = None
        for L in lines:
            # Attempt to capture AoA from filename patterns if needed (not implemented here)
            if "wing" in L.lower():
                nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", L)]
                if len(nums) >= 6:
                    totalC = nums[-1]
                    totalN = nums[-4] if len(nums) >= 4 else None
                    rows.append({"AoA_deg": current_aoa, "CL": totalC, "Lift_N": totalN})
        df = pd.DataFrame(rows)
    # Canonicalize column names
    cols = {c.lower(): c for c in df.columns}
    aoa_col = next((c for k, c in cols.items() if "aoa" in k or "angle" in k), None)
    cl_col = next((c for k, c in cols.items() if k in ("cl", "c_l", "lift")), None)
    cd_col = next((c for k, c in cols.items() if k in ("cd", "c_d", "drag")), None)
    vel_col = next((c for k, c in cols.items() if "vel" in k or "speed" in k), None)

    if aoa_col is None:
        aoa_col = next((c for c in df.columns if "aoa" in c.lower()), None)
    if cl_col is None:
        cl_col = next((c for c in df.columns if "cl" in c.lower()), None)
    if cd_col is None:
        cd_col = next((c for c in df.columns if "cd" in c.lower()), None)
    
    # We don't raise error if velocity is missing, just fill with NaN or ignore
    if aoa_col is None or cl_col is None or cd_col is None:
        raise ValueError(f"Couldn't find AoA/CL/CD columns in {path}. Found columns: {df.columns.tolist()}")
    
    out_data = {
        "AoA_deg": df[aoa_col].astype(float),
        "CL": df[cl_col].astype(float),
        "CD": df[cd_col].astype(float),
    }
    
    if vel_col:
        out_data["Velocity"] = df[vel_col].astype(float)
    else:
        out_data["Velocity"] = np.nan

    out = pd.DataFrame(out_data)
    return out

# -------------------------
# Main analysis routine
# -------------------------
def run_analysis(input_path: Path, ar=None, chord=None, area=None, out_dir: Path = Path(".")):
    df = load_data(input_path)
    df = df.dropna(subset=["AoA_deg", "CL", "CD"]).sort_values("AoA_deg")
    aoa = df["AoA_deg"].values
    CL = df["CL"].values
    CD = df["CD"].values

    # Detect stall (max CL)
    CLmax = np.nanmax(CL)
    idx_clmax = np.nanargmax(CL)
    aoa_stall = aoa[idx_clmax]

    # Fit lift curve
    slope_deg, slope_per_rad, alpha0, order, mask = fit_lift_curve(aoa, CL, use_fraction=0.8)

    # Fit drag polar
    CD0, k, pcov = fit_drag_polar(CL, CD)

    # Compute aspect ratio if not provided
    if ar is None:
        if area is not None and chord is not None:
            AR = area / (chord ** 2)
        elif area is not None and chord is None:
            print("AR not given. Using fallback: AR = area / chord^2 requires chord. Provide AR for Oswald e.")
            AR = None
        else:
            # Use defaults
            AR = DEFAULT_AR
    else:
        AR = ar

    e = None
    if AR and k and k > 0:
        e = 1.0 / (math.pi * AR * k)

    summary = {
        "CL_max": CLmax,
        "AoA_CLmax_deg": float(aoa_stall),
        "lift_slope_per_deg": float(slope_deg),
        "lift_slope_per_rad": float(slope_per_rad),
        "alpha_L0_deg": float(alpha0),
        "CD0": float(CD0),
        "k": float(k),
        "AR": AR,
        "Oswald_e": e,
    }

    # Plots
    out_dir.mkdir(parents=True, exist_ok=True)
    # CL vs AoA
    plt.figure(figsize=(7, 5))
    plt.plot(aoa, CL, "o-", label="data")
    aoa_sorted = np.sort(aoa)
    CL_fit = slope_deg * aoa_sorted + (-slope_deg * alpha0)
    plt.plot(aoa_sorted, CL_fit, "--", label=f"linear fit (slope={slope_deg:.4f}/deg)")
    plt.axvline(aoa_stall, color="r", linestyle=":", label=f"CL_max at {aoa_stall:.2f}°")
    plt.xlabel("AoA (deg)")
    plt.ylabel("CL")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / "CL_vs_AoA.png", dpi=200)
    # CD vs CL
    plt.figure(figsize=(7, 5))
    plt.plot(CL, CD, "o", label="data")
    CLs = np.linspace(np.min(CL), np.max(CL), 200)
    plt.plot(CLs, quadratic(CLs, CD0, k), "-", label=f"fit: CD0={CD0:.4e}, k={k:.4e}")
    plt.xlabel("CL")
    plt.ylabel("CD")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / "CD_vs_CL.png", dpi=200)

    # Save summary and detailed CSV
    out_summary = out_dir / "polar_summary.json"
    pd.Series(summary).to_json(out_summary)
    df_out = df.copy()
    df_out["CL_fit_linear"] = np.interp(df_out["AoA_deg"], aoa_sorted, CL_fit)
    df_out["CD_fit_quad"] = quadratic(df_out["CL"], CD0, k)
    df_out.to_csv(out_dir / "polar_points.csv", index=False)

    print("Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nPlots saved to {out_dir}")
    return summary, df_out

# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True, help="Path to CSV (AoA_deg, CL, CD) or a raw .frp/.txt")
    parser.add_argument("--ar", type=float, default=None, help="Aspect ratio (optional)")
    parser.add_argument("--chord", type=float, default=DEFAULT_CHORD, help="Chord length (m) if AR not provided; used with area to compute AR via area/chord^2")
    parser.add_argument("--area", type=float, default=DEFAULT_AREA, help="Reference planform area (m^2) - used if AR not provided")
    parser.add_argument("--out", "-o", default="polar_output", help="Output folder")
    args = parser.parse_args()
    run_analysis(Path(args.input), ar=args.ar, chord=args.chord, area=args.area, out_dir=Path(args.out))
