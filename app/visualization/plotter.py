import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

def plot_aoa_sweep(df, show_stall=False, stall_angle=None):
    """
    Generates an interactive Plotly figure with 4 subplots for AoA sweep analysis:
    CL vs AoA, CL vs CD, CD vs AoA, Efficiency vs AoA
    """
    
    # Check if 'Source' column exists for grouping, else treat as single source
    if 'Source' not in df.columns:
        df['Source'] = 'Current Run'
        
    sources = df['Source'].unique()
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Lift Curve (CL vs AoA)", "Drag Polar (CL vs CD)", 
                        "Drag Curve (CD vs AoA)", "Efficiency (L/D vs AoA)"),
        vertical_spacing=0.1,
        horizontal_spacing=0.1
    )
    
    colors = ['blue', 'red', 'green', 'purple', 'orange', 'cyan']
    
    for i, source in enumerate(sources):
        data = df[df['Source'] == source].sort_values("AoA_deg")
        color = colors[i % len(colors)]
        
        # 1. CL vs AoA
        fig.add_trace(go.Scatter(
            x=data["AoA_deg"], y=data["CL"], mode='lines+markers',
            name=f"{source} - CL", legendgroup=source, line=dict(color=color)
        ), row=1, col=1)
        
        # 2. Drag Polar (CL vs CD)
        fig.add_trace(go.Scatter(
            x=data["CD"], y=data["CL"], mode='lines+markers',
            name=f"{source} - Polar", legendgroup=source, line=dict(color=color), showlegend=False
        ), row=1, col=2)
        
        # 3. Drag Curve (CD vs AoA)
        fig.add_trace(go.Scatter(
            x=data["AoA_deg"], y=data["CD"], mode='lines+markers',
            name=f"{source} - CD", legendgroup=source, line=dict(color=color), showlegend=False
        ), row=2, col=1)
        
        # 4. Efficiency
        if "CD" in data.columns and "CL" in data.columns:
            data["Eff"] = data.apply(lambda row: row["CL"]/row["CD"] if row["CD"] != 0 else 0, axis=1)
            fig.add_trace(go.Scatter(
                x=data["AoA_deg"], y=data["Eff"], mode='lines+markers',
                name=f"{source} - Eff", legendgroup=source, line=dict(color=color), showlegend=False
            ), row=2, col=2)

    # Stall Angle Annotation
    if show_stall and stall_angle is not None:
        fig.add_vline(x=stall_angle, line_width=2, line_dash="dash", line_color="red", 
                      annotation_text=f"Stall: {stall_angle:.1f}°", row=1, col=1)

    fig.update_layout(height=800, width=1000, title_text="AoA Sweep Analysis", showlegend=True)
    fig.update_xaxes(title_text="AoA (deg)", row=1, col=1)
    fig.update_yaxes(title_text="CL", row=1, col=1)
    
    fig.update_xaxes(title_text="CD", row=1, col=2)
    fig.update_yaxes(title_text="CL", row=1, col=2)
    
    fig.update_xaxes(title_text="AoA (deg)", row=2, col=1)
    fig.update_yaxes(title_text="CD", row=2, col=1)
    
    fig.update_xaxes(title_text="AoA (deg)", row=2, col=2)
    fig.update_yaxes(title_text="L/D", row=2, col=2)

    return fig

def plot_velocity_sweep(df):
    """
    Generates an interactive Plotly figure with 3 subplots for Velocity sweep analysis.
    """
    # Check if 'Source' column exists
    if 'Source' not in df.columns:
        df['Source'] = 'Current Run'
        
    sources = df['Source'].unique()
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Lift vs Velocity", "Drag vs Velocity"),
        vertical_spacing=0.1
    )
    
    colors = ['blue', 'red', 'green', 'purple']
    
    for i, source in enumerate(sources):
        data = df[df['Source'] == source].sort_values("Velocity")
        color = colors[i % len(colors)]
        
        # 1. CL vs Velocity
        fig.add_trace(go.Scatter(
            x=data["Velocity"], y=data["CL"], mode='lines+markers',
            name=f"{source} - CL", legendgroup=source, line=dict(color=color)
        ), row=1, col=1)
        
        # 2. CD vs Velocity
        fig.add_trace(go.Scatter(
            x=data["Velocity"], y=data["CD"], mode='lines+markers',
            name=f"{source} - CD", legendgroup=source, line=dict(color=color), showlegend=False
        ), row=2, col=1)

    fig.update_layout(height=800, width=1000, title_text="Velocity Sweep Analysis", showlegend=True)
    fig.update_xaxes(title_text="Velocity (m/s)", row=1, col=1)
    fig.update_yaxes(title_text="CL", row=1, col=1)
    
    fig.update_xaxes(title_text="Velocity (m/s)", row=2, col=1)
    fig.update_yaxes(title_text="CD", row=2, col=1)

    return fig
