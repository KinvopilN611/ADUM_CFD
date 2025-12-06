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
        vertical_spacing=0.2,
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

def plot_richardson(n_c, v_c, n_m, v_m, n_f, v_f, extrapolated, dimension=2):
    """
    Plots the Grid Convergence Study: Result Value vs Grid Spacing (h).
    h is approximated as (1/N)^(1/D).
    """
    import numpy as np
    
    # Calculate representative grid spacing h
    # We normalize so fine grid h_fine is relative, but absolute 1/N^(1/D) is fine for plotting
    def get_h(n):
        return (1.0 / n) ** (1.0 / dimension)
    
    h_c = get_h(n_c)
    h_m = get_h(n_m)
    h_f = get_h(n_f)
    h_ext = 0.0
    
    # Data for plotting
    h_vals = [h_ext, h_f, h_m, h_c]
    v_vals = [extrapolated, v_f, v_m, v_c]
    labels = ["Extrapolated (h=0)", "Fine", "Medium", "Coarse"]
    colors = ["red", "blue", "blue", "blue"]
    symbols = ["star", "circle", "circle", "circle"]
    sizes = [15, 10, 10, 10]
    
    fig = go.Figure()
    
    # Add points
    fig.add_trace(go.Scatter(
        x=h_vals, y=v_vals,
        mode='markers+text',
        name='Grid Points',
        text=labels,
        textposition="top center",
        marker=dict(size=sizes, color=colors, symbol=symbols)
    ))
    
    # Add trend line (Dash) - simple connection
    fig.add_trace(go.Scatter(
        x=h_vals, y=v_vals,
        mode='lines',
        name='Convergence Trend',
        line=dict(color='gray', dash='dash'),
        hoverinfo='skip'
    ))
    
    fig.update_layout(
        title="Grid Convergence (Richardson Extrapolation)",
        xaxis_title=f"Grid Spacing Parameter h ~ (1/N)^(1/{dimension})",
        yaxis_title="Result Value",
        template="plotly_dark",
        showlegend=True
    )
    
    # Reverse X axis? Usually h=0 is on left.
    # X axis starts at 0.
    fig.update_xaxes(range=[0, h_c * 1.1])
    
    return fig

def plot_residuals(df_residuals):
    """
    Plots the residual history.
    Expects df_residuals to have 'iter' column and residual columns.
    """
    if df_residuals.empty or 'iter' not in df_residuals.columns:
        return go.Figure()

    fig = go.Figure()
    
    # Iterate over columns, skipping 'iter'
    for col in df_residuals.columns:
        if col == 'iter':
            continue
        
        fig.add_trace(go.Scatter(
            x=df_residuals['iter'], 
            y=df_residuals[col],
            mode='lines',
            name=col
        ))
        
    fig.update_layout(
        title="Simulation Residuals",
        xaxis_title="Iteration",
        yaxis_title="Residual (Log Scale)",
        yaxis_type="log",
        template="plotly_dark",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    return fig
