import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_aoa_sweep(df, show_stall=False, stall_angle=None):
    """
    Generates a figure with 4 subplots for AoA sweep analysis:
    CL vs AoA, CL vs CD, CD vs AoA, Efficiency vs AoA
    """
    fig = plt.figure(figsize=(10, 8))
    
    # 1. CL vs AoA
    ax1 = fig.add_subplot(221)
    ax1.plot(df["AoA_deg"], df["CL"], 'b-o', label="Data")
    ax1.set_title("Lift Curve ($C_L$ vs AoA)")
    ax1.set_xlabel("AoA (deg)")
    ax1.set_ylabel("$C_L$")
    ax1.grid(True)
    
    if show_stall and stall_angle is not None:
        ax1.axvline(x=stall_angle, color='r', linestyle='--', label=f"Stall: {stall_angle:.1f}°")
    ax1.legend()

    # 2. Drag Polar (CL vs CD)
    ax2 = fig.add_subplot(222)
    ax2.plot(df["CD"], df["CL"], 'g-o', label="Data")
    ax2.set_title("Drag Polar ($C_L$ vs $C_D$)")
    ax2.set_xlabel("$C_D$")
    ax2.set_ylabel("$C_L$")
    ax2.grid(True)
    ax2.legend()

    # 3. Drag Curve (CD vs AoA)
    ax3 = fig.add_subplot(223)
    ax3.plot(df["AoA_deg"], df["CD"], 'r-o', label="Data")
    ax3.set_title("Drag Curve ($C_D$ vs AoA)")
    ax3.set_xlabel("AoA (deg)")
    ax3.set_ylabel("$C_D$")
    ax3.grid(True)

    # 4. Efficiency (L/D vs AoA)
    ax4 = fig.add_subplot(224)
    if "CD" in df.columns and "CL" in df.columns:
        df["Eff"] = df.apply(lambda row: row["CL"]/row["CD"] if row["CD"] != 0 else 0, axis=1)
        ax4.plot(df["AoA_deg"], df["Eff"], 'm-o', label="Data")
        ax4.set_title("Efficiency ($L/D$ vs AoA)")
        ax4.set_xlabel("AoA (deg)")
        ax4.set_ylabel("$L/D$")
        ax4.grid(True)

    fig.tight_layout()
    return fig

def plot_velocity_sweep(df):
    """
    Generates a figure with 3 subplots for Velocity sweep analysis:
    CL vs Velocity, CD vs Velocity, Efficiency vs Velocity
    """
    fig = plt.figure(figsize=(10, 8))
    
    # Sort by Velocity
    df = df.sort_values("Velocity")

    # 1. CL vs Velocity
    ax1 = fig.add_subplot(211)
    ax1.plot(df["Velocity"], df["CL"], 'b-o', label="Data")
    ax1.set_title("Lift vs Velocity")
    ax1.set_xlabel("Velocity (m/s)")
    ax1.set_ylabel("$C_L$")
    ax1.grid(True)
    ax1.legend()

    # 2. CD vs Velocity
    ax2 = fig.add_subplot(212)
    ax2.plot(df["Velocity"], df["CD"], 'r-o', label="Data")
    ax2.set_title("Drag vs Velocity")
    ax2.set_xlabel("Velocity (m/s)")
    ax2.set_ylabel("$C_D$")
    ax2.grid(True)
    ax2.legend()

    # 3. Efficiency vs Velocity
    #ax3 = fig.add_subplot(223)
    #if "CD" in df.columns and "CL" in df.columns:
    #    df["Eff"] = df.apply(lambda row: row["CL"]/row["CD"] if row["CD"] != 0 else 0, axis=1)
    #   ax3.plot(df["Velocity"], df["Eff"], 'm-o', label="Data")
    #    ax3.set_title("Efficiency vs Velocity")
    #   ax3.set_xlabel("Velocity (m/s)")
    #    ax3.set_ylabel("$L/D$")
    #    ax3.grid(True)
    #    ax3.legend()

    fig.tight_layout()
    return fig
