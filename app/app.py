import streamlit as st
HEAD
import time

165b3bb337f7b527ffe7eff311f52b5f37ab6252
import json
import os
import sys
import pandas as pd
HEAD
import numpy as np
from pathlib import Path
import plotly.express as px
from components.file_browser import file_browser

# Add parent directory and modules to path to allow imports
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_dir)
sys.path.append(os.path.join(root_dir, 'modules'))


from pathlib import Path
from gui_utils import pick_file, pick_folder

# Add parent directory to path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
165b3bb337f7b527ffe7eff311f52b5f37ab6252

from journaling.journal_generator import generate_aoa_journal, generate_vs_journal
from automation.fluent_runner import run_fluent
from extraction.data_extractor import process_folder, run_stall_detection, parse_force_report
from visualization.plotter import plot_aoa_sweep, plot_velocity_sweep, plot_richardson, plot_residuals
HEAD
from analysis.richardson import calculate_richardson, generate_gci_report
from automation.output_parser import FluentOutputParser
from openfoam_runner.runner import OpenFOAMRunner
from automation.process_killer import stop_all_simulations
import tempfile

# Optimization Imports
from CFD_machine_learning import WingOptimizer, FIDELITY_LOW, FIDELITY_HIGH
from xflr5_integration.parametric_wing import ParametricWing, CSTAirfoil
from avl_integration.avl_runner import AVLRunner
from parametric_CAD.geometry_validation import GeometryValidator
from multi_fidelity_campaign import (
    build_wing_from_vector, wing_to_stl, MultiFidelityEvaluator, 
    evaluate_with_tweaks, TARGET_WING_AREA, AVL_PATH,
    get_conservative_bounds, is_physically_meaningful_design,
    conservative_candidate, _max_normalized_step, is_relaxed_naca9_design, plot_sensitivity_analysis
)

def render_path_selector(label, session_key, type="folder", file_types=None, default_path=None, key_suffix=""):
    """
    Helper to render a path selector with a browse button and file browser.
    """
    col1, col2 = st.columns([3, 1])
    
    # Bound directly to session_state
    with col1:
        st.text_input(label, key=session_key) 
        
    with col2:
        # Toggle browser visibility
        browser_state_key = f"show_browser_{session_key}{key_suffix}"
        if browser_state_key not in st.session_state:
            st.session_state[browser_state_key] = False
            
        btn_text = "Close" if st.session_state[browser_state_key] else "Browse"
        if st.button(btn_text, key=f"btn_browse_{session_key}{key_suffix}"):
            st.session_state[browser_state_key] = not st.session_state[browser_state_key]
            st.rerun()

    if st.session_state.get(f"show_browser_{session_key}{key_suffix}", False):
        with st.container():
             st.info(f"Selecting {label}")
             val = st.session_state.get(session_key, "")
             start_path = val if val and os.path.exists(val) else default_path
             
             selected = file_browser(
                title=f"Browse", 
                key_prefix=f"fb_{session_key}{key_suffix}", 
                type=type, 
                file_types=file_types, 
                default_path=start_path
            )
             if selected:
                st.session_state[session_key] = selected
                st.session_state[f"show_browser_{session_key}{key_suffix}"] = False
                st.rerun()
from analysis.richardson import calculate_richardson
from automation.output_parser import FluentOutputParser
165b3bb337f7b527ffe7eff311f52b5f37ab6252

# ... (rest of imports)

# ... (rest of app code until Tab 3)


# Load Settings
SETTINGS_PATH = Path("config/settings.json")
if SETTINGS_PATH.exists():
    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
else:
    settings = {}

HEAD
st.title("CFD Automation Controller")

# Sidebar - Mode Selection
mode = st.sidebar.radio("Select Mode", ["AoA Sweep", "Velocity Sweep", "GCI Calculator", "OpenFOAM Campaign", "Multi-Fi Optimization"])
is_fluent_mode = mode in ["AoA Sweep", "Velocity Sweep"]
is_gci_mode = mode == "GCI Calculator"
is_openfoam_mode = mode == "OpenFOAM Campaign"
is_multi_fi_mode = mode == "Multi-Fi Optimization"
is_openfoam_family = is_openfoam_mode or is_multi_fi_mode

st.title("Fluent Automation Controller")

# Sidebar - Mode Selection
mode = st.sidebar.radio("Select Mode", ["AoA Sweep", "Velocity Sweep"])
165b3bb337f7b527ffe7eff311f52b5f37ab6252

# Sidebar - Configuration
st.sidebar.header("Configuration")

# Initialize session state for paths if not exists
if 'fluent_path' not in st.session_state:
    st.session_state['fluent_path'] = settings.get("fluent_path", "D:\\Programi\\ANSYS Inc\\ANSYS Student\\v252\\fluent\\ntbin\\win64\\fluent.exe")
HEAD
if 'case_files' not in st.session_state:
    st.session_state['case_files'] = []

if 'case_file' not in st.session_state:
    st.session_state['case_file'] = ""
165b3bb337f7b527ffe7eff311f52b5f37ab6252
if 'output_dir' not in st.session_state:
    st.session_state['output_dir'] = settings.get("output_dir", "")
if 'journal_dir' not in st.session_state:
    st.session_state['journal_dir'] = settings.get("journal_dir", "")

HEAD
if is_fluent_mode:
    # Fluent Executable Picker
    st.sidebar.markdown("### Fluent Executable")
    render_path_selector(
        "Fluent Path", 
        "fluent_path", 
        type="file", 
        file_types=[".exe"],
        default_path="C:\\"
    )
    st.caption("Path to `fluent.exe` (e.g. `.../ANSYS Inc/v241/fluent/ntbin/win64/fluent.exe`)")

    # Case Folder Picker
    st.sidebar.markdown("### Case Path (Folder or File)")
    if 'case_dir' not in st.session_state:
        st.session_state['case_dir'] = ""

    render_path_selector(
        "Case Path",
        "case_dir",
        type="folder",
        default_path=str(Path.home())
    )

    # Watch for changes in case_dir to populate case_files
    current_case_path = st.session_state.get('case_dir', "")
    if current_case_path and os.path.exists(current_case_path):
        if os.path.isdir(current_case_path):
            case_p = Path(current_case_path)
            found_files = list(case_p.glob("*.cas")) + list(case_p.glob("*.cas.h5"))
            found_files = sorted([str(f) for f in found_files])
            if found_files != st.session_state['case_files']:
                st.session_state['case_files'] = found_files
        elif os.path.isfile(current_case_path):
            st.session_state['case_files'] = [current_case_path]

    if st.session_state['case_files']:
        st.sidebar.text_area("Selected Cases", value="\n".join(st.session_state['case_files']), height=100, disabled=True)
    else:
        st.sidebar.info("No cases found/selected.")

    # Output Directory Picker
    st.sidebar.markdown("### Output Directory")
    render_path_selector(
        "Output Directory",
        "output_dir",
        type="folder",
        default_path=str(Path.home())
    )
    st.caption("Directory where results (reports, plots) will be saved.")

    # Journal Directory Picker
    st.sidebar.markdown("### Journal Directory")
    render_path_selector(
        "Journal Directory",
        "journal_dir",
        type="folder",
        default_path=str(Path.home())
    )
    st.caption("Directory where generated .jou files will be saved.")


st.sidebar.divider()
st.sidebar.subheader("Simulation Parameters")

with st.sidebar.expander("Sweep Settings", expanded=True):
    if mode in ["AoA Sweep", "OpenFOAM Campaign", "Multi-Fi Optimization"]:
        min_aoa = st.number_input("Min AoA (deg)", value=settings.get("min_aoa", 0), help="Starting Angle of Attack.")
        max_aoa = st.number_input("Max AoA (deg)", value=settings.get("max_aoa", 1), help="Ending Angle of Attack.")
        n_angles = st.number_input("N Angles", value=settings.get("n_angles", 31), min_value=1, help="Total number of angles to simulate.")
        velocity = st.number_input("Velocity (m/s)", value=settings.get("velocity", 20.0), min_value=0.1, help="Flow velocity magnitude.")
        
        if min_aoa >= max_aoa:
            st.error("Min AoA must be less than Max AoA!")
    elif mode == "Velocity Sweep":
        min_vel = st.number_input("Min Velocity", value=settings.get("min_vel", 2.0), help="Starting Velocity.")
        max_vel = st.number_input("Max Velocity", value=settings.get("max_vel", 20.0), help="Ending Velocity.")
        n_vel = st.number_input("N Velocities", value=settings.get("n_vel", 10), min_value=2)
        angle = st.number_input("Angle of Attack (deg)", value=settings.get("angle", 3.0))

        if min_vel >= max_vel:
            st.error("Min Velocity must be less than Max Velocity!")
    else:
        st.caption("No sweep settings needed for this mode.")

if is_fluent_mode or is_openfoam_family:
    with st.sidebar.expander("Geometry & Reference", expanded=False):
        area = st.number_input("Ref Area (m^2)", value=settings.get("area", 0.3), format="%.4f", min_value=0.0001, help="Reference area for CL/CD calculation.")
        length = st.number_input("Ref Length (m)", value=settings.get("chord", 0.4), format="%.4f", min_value=0.0001, help="Reference length (Chord) for coefficients.")

if is_fluent_mode:
    with st.sidebar.expander("Solver Settings", expanded=False):
        iterations = st.number_input("Iterations per Point", value=settings.get("iterations", 150), min_value=10, help="Number of iterations to run for each data point.")
        n_cores = st.number_input("CPU Cores", value=settings.get("n_cores", 4), min_value=1, max_value=32, help="Number of parallel processes for Fluent.")

if is_fluent_mode:
    with st.sidebar.expander("Zone Definitions (Advanced)", expanded=False):
        st.info("Match these with your Named Selections in Fluent.")
        thread_name_1 = st.text_input("Zone 1 (Main)", value=settings.get("thread_name_1", "wing"), help="Main wall zone (e.g., wing).")
        thread_name_2 = st.text_input("Zone 2 (Fluid)", value=settings.get("thread_name_2", "fluid:1"), help="Fluid domain zone.")
        thread_name_3 = st.text_input("Zone 3 (Optional)", value=settings.get("thread_name_3", "()"))
        thread_name_4 = st.text_input("Zone 4 (Optional)", value=settings.get("thread_name_4", "()"))


if is_fluent_mode:
    with st.sidebar.expander("Visualization Settings"):
        surface_1 = st.text_input("Surface 1 Name", value=settings.get("surface_1", "slice_1"), help="Name for the first slice plane.")
        plane_dist_1 = st.number_input("Surface 1 Z-Loc", value=settings.get("plane_dist_1", 0.1), format="%.4f")
        surface_2 = st.text_input("Surface 2 Name", value=settings.get("surface_2", "slice_2"))
        plane_dist_2 = st.number_input("Surface 2 Z-Loc", value=settings.get("plane_dist_2", 0.5), format="%.4f")
        surface_3 = st.text_input("Surface 3 Name", value=settings.get("surface_3", "slice_3"))
        plane_dist_3 = st.number_input("Surface 3 Z-Loc", value=settings.get("plane_dist_3", 0.9), format="%.4f")
        paths_to_skip = st.number_input("Pathlines Skip", value=settings.get("paths_to_skip", 5), min_value=0, help="Density of pathlines (higher = fewer lines).")
        enable_visualization = st.checkbox("Enable Visualization", value=settings.get("enable_visualization", True), help="Uncheck to speed up simulation by skipping image generation.")

# OpenFOAM Specific Sidebar
if mode in ["OpenFOAM Campaign", "Multi-Fi Optimization"]:
    st.sidebar.markdown("---")
    st.sidebar.subheader("OpenFOAM & Optimization Settings")
    
    if mode == "Multi-Fi Optimization":
        with st.sidebar.expander("Optimization Workflow", expanded=True):
             n_low = st.number_input("Low-Fi (AVL) Designs", value=settings.get("n_low", 10), min_value=2, help="Number of initial designs for building the surrogate model.")
             n_iter = st.number_input("High-Fi (BO) Iterations", value=settings.get("n_iter", 5), min_value=1, help="Number of surrogate-based optimization cycles with OpenFOAM.")
             
    # Paths
    of_work_dir = st.sidebar.text_input("Work Directory", value=settings.get("of_work_dir", r"D:\Runs"))
    
    st.sidebar.markdown("**Wing STL Path**")
    default_stl = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "models", "optimized_wing.stl")
    if not os.path.exists(default_stl):
        default_stl = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "modules", "openfoam_runner", "wngRaw.stl")

        
    of_stl_path = st.sidebar.text_input("Wing STL Path", value=settings.get("of_stl_path", default_stl))
    
    # st.sidebar.markdown("**Far Field STL Path**")
    # of_far_field_stl_path removed
    
    with st.sidebar.expander("Mesh Settings"):
        of_nx = st.number_input("Nx (Cells)", value=200)
        of_ny = st.number_input("Ny (Cells)", value=40)
        of_nz = st.number_input("Nz (Cells)", value=40)
        of_ref_min = st.number_input("Refinement Min", value=5)
        of_ref_max = st.number_input("Refinement Max", value=7)
        
    with st.sidebar.expander("Solver Settings"):
        of_n_cores = st.number_input("CPU Cores", value=settings.get("of_n_cores", settings.get("n_cores", 4)), min_value=1, max_value=64)
        of_end_time = st.number_input("Max Iterations", value=500)

    with st.sidebar.expander("Reference Values"):
        of_area = st.number_input("Ref Area (m^2)", value=settings.get("area", 0.3), format="%.4f", key="of_area")
        of_length = st.number_input("Ref Length (m)", value=settings.get("chord", 0.4), format="%.4f", key="of_length")

# --- Stop All Simulations Button ---
st.sidebar.divider()
if st.sidebar.button("🛑 STOP ALL SIMULATIONS", type="primary", width='stretch', help="Immediately terminates all running Fluent and OpenFOAM processes."):
    with st.spinner("Stopping all simulations..."):
        stop_all_simulations()
        st.sidebar.success("Termination command sent.")
        # Brief pause to let processes die before possible rerun of app logic
        time.sleep(1)
        st.rerun()

# Access paths from session state
fluent_path = st.session_state.get('fluent_path', "")
case_files = st.session_state.get('case_files', [])
output_dir = st.session_state.get('output_dir', "")
journal_dir = st.session_state.get('journal_dir', "")

# Main Area

# GCI Calculator Mode Exclusive View
if mode == "GCI Calculator":
    st.header("Grid Convergence Index (GCI) Calculator")
    st.markdown("Calculate GCI and perform Richardson Extrapolation in a formal reporting style.")
    
    gci_mode = st.radio("Analysis Type", ["Single Point", "Sweep (CSV)"], horizontal=True)
    
    if gci_mode == "Single Point":
        col_input, col_res = st.columns([1, 1.5])
        
        with col_input:
            st.subheader("Grid Inputs")
            
            dimension = st.radio("Dimension", [2, 3], index=1, horizontal=True)
            
            st.markdown("**Fine Grid (1)**")
            n1 = st.number_input("N1 (Cells)", value=400000, step=1000)
            f1 = st.number_input("f1 (Value)", value=0.0, format="%.6f")
            
            st.markdown("**Medium Grid (2)**")
            n2 = st.number_input("N2 (Cells)", value=200000, step=1000)
            f2 = st.number_input("f2 (Value)", value=0.0, format="%.6f")
            
            st.markdown("**Coarse Grid (3)**")
            n3 = st.number_input("N3 (Cells)", value=100000, step=1000)
            f3 = st.number_input("f3 (Value)", value=0.0, format="%.6f")
            
            if st.button("Calculate GCI", type="primary"):
                st.session_state['run_gci'] = True

        with col_res:
             if st.session_state.get('run_gci', False):
                 if n1 <= n2 or n2 <= n3:
                     st.error("Error: Grid counts must satisfy N1 > N2 > N3")
                 else:
                     report = generate_gci_report(n1, f1, n2, f2, n3, f3, dimension)
                     if "error" in report:
                         st.error(report['error'])
                     else:
                         st.success("Calculation Complete")
                         st.markdown(report['markdown'])
                         
                         # Interactive Plot
                         st.subheader("Convergence Plot")
                         res_data = report['data']
                         fig = plot_richardson(n3, f3, n2, f2, n1, f1, res_data['extrapolated'], dimension)
                         st.plotly_chart(fig, width='stretch')
    
    elif gci_mode == "Sweep (CSV)":
        st.subheader("Batch Input")
        st.markdown("Upload results for **Coarse**, **Medium**, and **Fine** grids as CSVs.")
        
        # Helper to load DF
        def load_df(uploaded):
            if uploaded is None: return None
            try:
                if uploaded.name.endswith(".csv"):
                    return pd.read_csv(uploaded)
                return pd.read_csv(uploaded) # Fallback
            except Exception as e:
                st.error(f"Error loading {uploaded.name}: {e}")
                return None

        # Grid inputs constant for sweep
        col_g, col_up = st.columns([1, 2])
        with col_g:
            st.markdown("**Grid Settings (Constant)**")
            dimension = st.radio("Dimension", [2, 3], index=1, horizontal=True, key="dim_sweep")
            n1 = st.number_input("N1 (Fine)", value=400000, step=1000, key="n1_sw")
            n2 = st.number_input("N2 (Medium)", value=200000, step=1000, key="n2_sw")
            n3 = st.number_input("N3 (Coarse)", value=100000, step=1000, key="n3_sw")
            
        with col_up:
             st.markdown("**Upload Files**")
             c1, c2, c3 = st.columns(3)
             file_c = c1.file_uploader("Coarse", type=["csv"], key="batch_c")
             file_m = c2.file_uploader("Medium", type=["csv"], key="batch_m")
             file_f = c3.file_uploader("Fine", type=["csv"], key="batch_f")

        if file_c and file_m and file_f:
            df_c = load_df(file_c)
            df_m = load_df(file_m)
            df_f = load_df(file_f)
            
            if df_c is not None and df_m is not None and df_f is not None:
                st.divider()
                st.markdown("### Configuration")
                
                common_cols = list(set(df_f.columns) & set(df_m.columns) & set(df_c.columns))
                common_cols.sort()
                
                cc1, cc2, cc3 = st.columns([1,1,1])
                param_col = cc1.selectbox("Parameter (X-Axis)", common_cols, index=common_cols.index("AoA_deg") if "AoA_deg" in common_cols else 0)
                val_col = cc2.selectbox("Value (Y-Axis)", common_cols, index=common_cols.index("CL") if "CL" in common_cols else 0)
                
                if cc3.button("Run Batch Analysis", type="primary"):
                    # Merge Logic
                    df_merged = df_f[[param_col, val_col]].rename(columns={val_col: 'val_fine'})
                    df_merged = df_merged.merge(df_m[[param_col, val_col]].rename(columns={val_col: 'val_medium'}), on=param_col, how='inner')
                    df_merged = df_merged.merge(df_c[[param_col, val_col]].rename(columns={val_col: 'val_coarse'}), on=param_col, how='inner')
                    
                    if df_merged.empty:
                        st.error("Merged dataset is empty. Check X-Axis values.")
                    else:
                        st.success(f"Processing {len(df_merged)} points...")
                        
                        # Diagnostic: Show sample point to verify grid ordering
                        st.info(f"""
**Grid Check (first data point):**
- Fine Grid (N={n1:,}): {val_col} = {df_merged['val_fine'].iloc[0]:.6f}
- Medium Grid (N={n2:,}): {val_col} = {df_merged['val_medium'].iloc[0]:.6f}
- Coarse Grid (N={n3:,}): {val_col} = {df_merged['val_coarse'].iloc[0]:.6f}

**Expected:** For typical convergence, values should be close but show a trend.
**Warning:** If p values are very high (>10), your grids might be in the wrong order or nearly identical.
                        """)
                        
                        res = calculate_richardson(
                            n1, df_merged['val_fine'].values, 
                            n2, df_merged['val_medium'].values, 
                            n3, df_merged['val_coarse'].values, 
                            dimension
                        )
                        
                        if "error" in res:
                            st.error(res['error'])
                        else:
                            df_merged['p'] = res['p']
                            df_merged['gci_fine'] = res['gci_fine']
                            df_merged['extrapolated'] = res['extrapolated']
                            df_merged['convergence_type'] = res['convergence_type']
                            
                            # Calculate grid differences for diagnostics
                            df_merged['epsilon_21'] = df_merged['val_medium'] - df_merged['val_fine']
                            df_merged['epsilon_32'] = df_merged['val_coarse'] - df_merged['val_medium']
                            df_merged['epsilon_21_pct'] = (df_merged['epsilon_21'] / df_merged['val_fine'].abs()) * 100
                            df_merged['epsilon_32_pct'] = (df_merged['epsilon_32'] / df_merged['val_medium'].abs()) * 100
                            
                            # Show diagnostic table
                            st.subheader("Grid Difference Analysis")
                            st.markdown("""
**Purpose:** Verify grid ordering and convergence behavior.
- **ε₂₁ = f₂ - f₁** (Medium - Fine): Should be small
- **ε₃₂ = f₃ - f₂** (Coarse - Medium): Should be larger than ε₂₁ for monotonic convergence
- **Sign:** Both should have the same sign for monotonic convergence
                            """)
                            
                            diag_df = df_merged[[param_col, 'val_fine', 'val_medium', 'val_coarse', 
                                                'epsilon_21', 'epsilon_21_pct', 'epsilon_32', 'epsilon_32_pct']].copy()
                            st.dataframe(diag_df, width='stretch')
                            
                            st.subheader("GCI Results")
                            st.write(df_merged[[param_col, 'p', 'gci_fine', 'extrapolated', 'convergence_type']])
                            
                            # Plot 1: GCI Uncertainty Band
                            from visualization.plotter import plot_gci_sweep
                            fig = plot_gci_sweep(df_merged, param_col, 'val_fine', 'gci_fine', 'extrapolated')
                            st.plotly_chart(fig, width='stretch')
                            
                            # Plot 2: Grid Differences (replaces GCI plot)
                            import plotly.graph_objects as go
                            fig_diff = go.Figure()
                            
                            fig_diff.add_trace(go.Scatter(
                                x=df_merged[param_col],
                                y=df_merged['epsilon_21'].abs(),
                                mode='lines+markers',
                                name='|ε₂₁| (Medium-Fine)',
                                line=dict(color='blue', width=2),
                                marker=dict(size=8)
                            ))
                            
                            fig_diff.add_trace(go.Scatter(
                                x=df_merged[param_col],
                                y=df_merged['epsilon_32'].abs(),
                                mode='lines+markers',
                                name='|ε₃₂| (Coarse-Medium)',
                                line=dict(color='red', width=2),
                                marker=dict(size=8)
                            ))
                            
                            fig_diff.update_layout(
                                title=f"Grid Differences vs {param_col}",
                                xaxis_title=param_col,
                                yaxis_title="Absolute Difference in " + val_col,
                                template="plotly_dark",
                                hovermode="x unified",
                                legend=dict(x=0.02, y=0.98)
                            )
                            fig_diff.update_yaxes(type="log")  # Log scale to see both
                            st.plotly_chart(fig_diff, width='stretch')


    # Stop rendering the standard tabs if in GCI mode
    st.stop()

# -----------------------------------------------------------------------------
# Standard Logic (AoA / Velocity Sweep)
# -----------------------------------------------------------------------------
if is_fluent_mode:
    st.subheader("Run Simulation")
    
    # Quick Start / Validation
    with st.expander("Quick Start Guide", expanded=not case_files):
        st.markdown("""
        **How to run a simulation:**
        1. **Select Fluent Executable**: Go to the sidebar and find your `fluent.exe`.
        2. **Select Case Files**: Choose the folder containing your `.cas` or `.cas.h5` files.
        3. **Configure Sweep**: Set your Min/Max angles or velocities in "Sweep Settings".
        4. **Check Zones**: Ensure "Zone 1" matches your wall zone name (e.g., `wing`, `airfoil`).
        5. **Run**: Click "**Generate Journal & Run**" below.
        """)
        
    validation_passed = True
    if not fluent_path or not os.path.exists(fluent_path):
        st.error("❌ Fluent executable not found! Please check the path in the sidebar.")
        validation_passed = False
    elif not case_files:
        st.warning("⚠️ No Case files selected. Please choose a folder with .cas files.")
        validation_passed = False
    else:
        st.success("✅ Configuration looks good. Ready to run.")
        

# Fluent Executable Picker
col1, col2 = st.sidebar.columns([3, 1])
with col2:
    if st.button("Browse", key="browse_fluent"):
        path, err = pick_file("Select Fluent Executable", [("Executables", "*.exe"), ("All files", "*.*")])
        if err:
            st.error(f"Error: {err}")
        elif path:
            st.session_state['fluent_path'] = path

with col1:
    # Use key='fluent_path' so it binds directly to the session state variable we update
    st.text_input("Fluent Executable", key="fluent_path")

# Case File Picker
col1, col2 = st.sidebar.columns([3, 1])
with col2:
    if st.button("Browse", key="browse_case"):
        path, err = pick_file("Select Case File", [("Fluent Case", "*.cas;*.cas.h5"), ("All files", "*.*")])
        if err:
            st.error(f"Error: {err}")
        elif path:
            st.session_state['case_file'] = path

with col1:
    st.text_input("Case File (.cas)", key="case_file")

# Output Directory Picker
col1, col2 = st.sidebar.columns([3, 1])
with col2:
    if st.button("Browse", key="browse_output"):
        path, err = pick_folder("Select Output Directory")
        if err:
            st.error(f"Error: {err}")
        elif path:
            st.session_state['output_dir'] = path
with col1:
    st.text_input("Output Directory", key="output_dir")

# Journal Directory Picker
col1, col2 = st.sidebar.columns([3, 1])
with col2:
    if st.button("Browse", key="browse_journal"):
        path, err = pick_folder("Select Journal Directory")
        if err:
            st.error(f"Error: {err}")
        elif path:
            st.session_state['journal_dir'] = path
with col1:
    st.text_input("Journal Directory", key="journal_dir")

st.sidebar.subheader("Parameters")
if mode == "AoA Sweep":
    min_aoa = st.sidebar.number_input("Min AoA", value=settings.get("min_aoa", -5.0))
    max_aoa = st.sidebar.number_input("Max AoA", value=settings.get("max_aoa", 25.0))
    n_angles = st.sidebar.number_input("N Angles", value=settings.get("n_angles", 31))
    velocity = st.sidebar.number_input("Velocity (m/s)", value=settings.get("velocity", 20.0))
else:
    min_vel = st.sidebar.number_input("Min Velocity", value=settings.get("min_vel", 2.0))
    max_vel = st.sidebar.number_input("Max Velocity", value=settings.get("max_vel", 20.0))
    n_vel = st.sidebar.number_input("N Velocities", value=settings.get("n_vel", 10))
    angle = st.sidebar.number_input("Angle of Attack (deg)", value=settings.get("angle", 0.0))

iterations = st.sidebar.number_input("Iterations", value=settings.get("iterations", 150))
n_cores = st.sidebar.number_input("Cores", value=settings.get("n_cores", 4))
area = st.sidebar.number_input("Ref Area", value=settings.get("area", 0.3889), format="%.4f")
length = st.sidebar.number_input("Ref Length", value=settings.get("chord", 0.4), format="%.4f")

# Access paths from session state
# Since we used the keys in text_input, the session state is automatically updated if user types
# And if we update session state programmatically, the text input updates on rerun.
fluent_path = st.session_state['fluent_path']
case_file = st.session_state['case_file']
output_dir = st.session_state['output_dir']
journal_dir = st.session_state['journal_dir']

# Main Area
tab1, tab2, tab3 = st.tabs(["Simulation Control", "Results & Analysis", "Richardson Extrapolation"])

with tab1:
    st.subheader("Run Simulation")
    
165b3bb337f7b527ffe7eff311f52b5f37ab6252
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Generate Journal Only"):
HEAD
            if not case_files:
                st.error("Please specify Case file(s).")
            else:
                try:
                    st.info("Generating Journals...")
                    generated_journals = []
                    for c_file in case_files:
                        if mode == "AoA Sweep":
                            j_path = generate_aoa_journal(
                                c_file, min_aoa, max_aoa, n_angles, velocity, 
                                iterations, area, length, output_dir, journal_dir, thread_name_1, thread_name_2, thread_name_3, thread_name_4,
                                surface_1, plane_dist_1, surface_2, plane_dist_2, surface_3, plane_dist_3, paths_to_skip, enable_visualization
                            )
                        else:
                            j_path = generate_vs_journal(
                                c_file, min_vel, max_vel, n_vel, angle, 
                                iterations, area, length, output_dir, journal_dir, thread_name_1, thread_name_2, thread_name_3, thread_name_4
                            )
                        generated_journals.append(j_path)
                    
                    st.success(f"Generated {len(generated_journals)} journals.")
                    for j in generated_journals:
                        st.text(f"Created: {j}")

            if not case_file:
                st.error("Please specify Case file.")
            else:
                try:
                    st.info("Generating Journal...")
                    if mode == "AoA Sweep":
                        journal_path = generate_aoa_journal(
                            case_file, min_aoa, max_aoa, n_angles, velocity, 
                            iterations, area, length, output_dir, journal_dir
                        )
                    else:
                        journal_path = generate_vs_journal(
                            case_file, min_vel, max_vel, n_vel, angle, 
                            iterations, area, length, output_dir, journal_dir
                        )
                    
                    st.success(f"Journal created: {journal_path}")
165b3bb337f7b527ffe7eff311f52b5f37ab6252
                except Exception as e:
                    st.error(f"Error: {e}")
    
    with col2:
HEAD
        btn_run = st.button("Generate Journal & Run", disabled=not validation_passed, type="primary")
        if btn_run:
            if not case_files or not fluent_path: # Double check
                st.error("Please specify Fluent path and Case file(s).")
            else:
                try:

        if st.button("Generate Journal & Run"):
            if not case_file or not fluent_path:
                st.error("Please specify Fluent path and Case file.")
            else:
                try:
                    # 1. Generate Journal
                    st.info("Generating Journal...")
                    if mode == "AoA Sweep":
                        journal_path = generate_aoa_journal(
                            case_file, min_aoa, max_aoa, n_angles, velocity, 
                            iterations, area, length, output_dir, journal_dir
                        )
                    else:
                        journal_path = generate_vs_journal(
                            case_file, min_vel, max_vel, n_vel, angle, 
                            iterations, area, length, output_dir, journal_dir
                        )
                    
                    st.success(f"Journal created: {journal_path}")
                    
                    # 2. Run Fluent
                    st.info("Running Fluent... (Check logs below)")
                    
165b3bb337f7b527ffe7eff311f52b5f37ab6252
                    # Layout for monitoring
                    monitor_col1, monitor_col2 = st.columns([1, 2])
                    with monitor_col1:
                        st.markdown("**Live Log**")
                        log_placeholder = st.empty()
                    with monitor_col2:
 HEAD
                            st.markdown("**Residuals**")
                            residual_plot_placeholder = st.empty()

                         st.markdown("**Residuals**")
                         residual_plot_placeholder = st.empty()
165b3bb337f7b527ffe7eff311f52b5f37ab6252
                    
                    logs = []
                    parser = FluentOutputParser()
                    residuals_data = [] # List of dicts
                    
 HEAD
                    total_cases = len(case_files)
                    
                    for idx, c_file in enumerate(case_files):
                        case_name = Path(c_file).stem
                        st.info(f"Processing Case {idx+1}/{total_cases}: {case_name}")
                        
                        # 1. Generate Journal for this case
                        if mode == "AoA Sweep":
                            journal_path = generate_aoa_journal(
                                c_file, min_aoa, max_aoa, n_angles, velocity, 
                                iterations, area, length, output_dir, journal_dir, thread_name_1, thread_name_2, thread_name_3, thread_name_4,
                                surface_1, plane_dist_1, surface_2, plane_dist_2, surface_3, plane_dist_3, paths_to_skip, enable_visualization
                            )
                        else:
                            journal_path = generate_vs_journal(
                                c_file, min_vel, max_vel, n_vel, angle, 
                                iterations, area, length, output_dir, journal_dir, thread_name_1, thread_name_2, thread_name_3, thread_name_4
                            )
                        
                        # 2. Run Fluent
                        try:
                            # Reset residuals for new case or keep accumulating? 
                            # Usually residuals are per-run. Let's clear residuals plot for new case but keep logs?
                            # Or maybe just append distinct logs.
                            # Let's clear residuals data for each case so the plot reflects current run.
                            residuals_data = [] 
                            
                            for line in run_fluent(journal_path, fluent_path, n_cores):
                                logs.append(f"[{case_name}] {line}")
                                
                                # Update log window
                                if len(logs) % 10 == 0:
                                    log_placeholder.code("\n".join(logs[-20:]))
                                
                                # Parse Residuals
                                data_row = parser.parse_line(line)
                                if data_row:
                                    residuals_data.append(data_row)
                                    if len(residuals_data) % 5 == 0:
                                        df_res = pd.DataFrame(residuals_data)
                                        fig_res = plot_residuals(df_res)
                                        residual_plot_placeholder.plotly_chart(fig_res, width='stretch', key=f"res_{case_name}_{len(residuals_data)}")

                                # Plotting Results
                                if len(logs) % 100 == 0:
                                    df = process_folder(output_dir)
                                    if mode == "AoA Sweep":
                                        fig = plot_aoa_sweep(df)
                                    else:
                                        fig = plot_velocity_sweep(df)
                                    # Optional: Update a results placeholder if we added one
                            
                            st.success(f"Completed Case: {case_name}")
                            
                        except Exception as e:
                            st.error(f"Fluent execution failed for {case_name}: {e}")
                            # Continue to next case?
                            continue

                    # Final Update
                    log_placeholder.code("\n".join(logs[-20:]))
                    st.success("All simulations completed!")

                    try:
                        for line in run_fluent(journal_path, fluent_path, n_cores):
                            logs.append(line)
                            
                            # Update log window every few lines
                            if len(logs) % 10 == 0:
                                log_placeholder.code("\n".join(logs[-20:]))
                            
                            # Parse Residuals
                            data_row = parser.parse_line(line)
                            if data_row:
                                residuals_data.append(data_row)
                                # Update Plot every X iterations to save performance
                                if len(residuals_data) % 5 == 0:
                                    df_res = pd.DataFrame(residuals_data)
                                    fig_res = plot_residuals(df_res)
                                    residual_plot_placeholder.plotly_chart(fig_res, use_container_width=True, key=f"res_{len(residuals_data)}")

                            # Plotting Results (AoA/Velocity) - Check output folder occassionally
                            if len(logs) % 50 == 0:
                                df = process_folder(output_dir)
                                if mode == "AoA Sweep":
                                    fig = plot_aoa_sweep(df)
                                else:
                                    fig = plot_velocity_sweep(df)
                                # We don't display it here to avoid cluttering monitored stream, 
                                # results are in Tab 2 anyway or we can add a placeholder.
                                # For now, let's keep it simple.

                        # Final Update
                        log_placeholder.code("\n".join(logs[-20:]))
                        if residuals_data:
                             df_res = pd.DataFrame(residuals_data)
                             fig_res = plot_residuals(df_res)
                             residual_plot_placeholder.plotly_chart(fig_res, use_container_width=True, key="res_final")
                        
                        st.success("Fluent simulation completed!")
                        
                    except Exception as e:
                        st.error(f"Fluent execution failed: {e}")
165b3bb337f7b527ffe7eff311f52b5f37ab6252
                        
                except Exception as e:
                    st.error(f"Error: {e}")

 HEAD
    st.divider()

with tab2:
165b3bb337f7b527ffe7eff311f52b5f37ab6252
    st.subheader("Results Analysis")
    
    # 1. Load Data from Output Directory
    df_current = None
    if st.button("Load/Refresh Data"):
        if not output_dir:
            st.warning("Please specify output directory.")
        else:
            df_current = process_folder(output_dir)
            if df_current is not None:
                df_current['Source'] = 'Current Run'
                st.session_state['df_current'] = df_current
                st.success(f"Loaded {len(df_current)} data points from output folder.")
            else:
                st.warning("No data found in output directory.")
    
    # 2. Upload CSVs
    uploaded_files = st.file_uploader("Upload CSV Results", type="csv", accept_multiple_files=True)
    
    # Validation and Merging
    if 'df_current' in st.session_state:
        df_current = st.session_state['df_current']
    
    df_combined = pd.DataFrame()
    if df_current is not None:
        df_combined = pd.concat([df_combined, df_current], ignore_index=True)
        
    if uploaded_files:
        for uploaded_file in uploaded_files:
            try:
                # Assuming uploaded CSVs match the structure or are compatible
                # If they are exported from this tool, they should match
                # If they are raw .frp files, we can't easily parse them from upload stream with current logic
                # For now assume processed CSVs
                df_upload = pd.read_csv(uploaded_file)
                if 'Source' not in df_upload.columns:
                    df_upload['Source'] = uploaded_file.name
                df_combined = pd.concat([df_combined, df_upload], ignore_index=True)
            except Exception as e:
                st.error(f"Error loading {uploaded_file.name}: {e}")

    if not df_combined.empty:
        st.dataframe(df_combined)
        
        # Plotting
        if mode == "AoA Sweep":
 HEAD
            # Stall Detection
            # Stall Detection and Graph Options
            st.subheader("Graph Options")
            
            # 1. Stall Detection Toggle
            enable_stall = st.checkbox("Enable Stall Detection", value=True)
            
            # 2. X-Axis Offsets
            x_offsets = {}
            with st.expander("X-Axis Offsets"):
                if 'Source' in df_combined.columns:
                    sources = df_combined['Source'].unique()
                    for source in sources:
                        # Use a unique key for each source's offset input
                        offset_val = st.number_input(f"Offset for {source}", value=0.0, step=0.5, key=f"offset_{source}")
                        if offset_val != 0:
                            x_offsets[source] = offset_val
            
            # Perform Stall Detection
            stall_results = {}
            if enable_stall:
                st.subheader("Stall Detection Results")
                if 'Source' in df_combined.columns:
                    sources = df_combined['Source'].unique()
                    for source in sources:
                        df_source = df_combined[df_combined['Source'] == source]
                        stall_angle, error = run_stall_detection(df_source)
                        
                        if stall_angle is not None:
                            stall_results[source] = stall_angle
                            st.success(f"**{source}**: Stall at **{stall_angle:.2f}°**")
                        elif error:
                            st.warning(f"**{source}**: {error}")
                        else:
                            st.info(f"**{source}**: No stall detected")
            
            st.subheader("Analysis Plots")
            # Pass stall_results and x_offsets to the plotter
            fig = plot_aoa_sweep(df_combined, show_stall=enable_stall, stall_angles=stall_results, x_offsets=x_offsets)
            st.plotly_chart(fig, width='stretch')
        else:
            fig = plot_velocity_sweep(df_combined)
            st.plotly_chart(fig, width='stretch')

    st.divider()

            # Stall Detection (run only on current run or first source to avoid confusion, or handle multi)
            # For simplicity, calculate for the 'Current Run' or first source
            stall_angle = None
            if 'Source' in df_combined.columns:
                primary_source = df_combined['Source'].iloc[0]
                df_primary = df_combined[df_combined['Source'] == primary_source]
                stall_angle, error = run_stall_detection(df_primary)
                if stall_angle:
                    st.metric(f"Detected Stall Angle ({primary_source})", f"{stall_angle:.2f} °")
                elif error and primary_source == 'Current Run': 
                     # Only warn for current run, external CSVs might be partial
                    st.warning(f"Stall detection info ({primary_source}): {error}")
            
            fig = plot_aoa_sweep(df_combined, show_stall=True, stall_angle=stall_angle)
            st.plotly_chart(fig, use_container_width=True)
        else:
            fig = plot_velocity_sweep(df_combined)
            st.plotly_chart(fig, use_container_width=True)

with tab3:
165b3bb337f7b527ffe7eff311f52b5f37ab6252
    st.subheader("Richardson Extrapolation & Grid Convergence")
    st.markdown("""
    Perform a **Grid Convergence Study** using results from Coarse, Medium, and Fine meshes.
    Enter the **Number of Cells** and the **Result Value** (e.g., $C_L$ or $C_D$) for each.
    """)
    
    col_dim, col_dummy = st.columns([1, 3])
    with col_dim:
        dimension = st.radio("Simulation Dimension", [2, 3], index=1, help="2 for 2D airfoils, 3 for 3D wings")
    
    col_c, col_m, col_f = st.columns(3)
    
    with col_c:
        st.markdown("### Coarse Mesh")
        n_c = st.number_input("Cells (Coarse)", min_value=1, value=100000, step=1000, key="n_coarse")
        v_c = st.number_input("Value (Coarse)", value=0.0, format="%.6f", key="v_coarse")
        
    with col_m:
        st.markdown("### Medium Mesh")
        n_m = st.number_input("Cells (Medium)", min_value=1, value=200000, step=1000, key="n_medium")
        v_m = st.number_input("Value (Medium)", value=0.0, format="%.6f", key="v_medium")

    with col_f:
        st.markdown("### Fine Mesh")
        n_f = st.number_input("Cells (Fine)", min_value=1, value=400000, step=1000, key="n_fine")
        v_f = st.number_input("Value (Fine)", value=0.0, format="%.6f", key="v_fine")
        
 HEAD
    st.markdown("---")
    st.markdown("**Load Values from Files (Optional)**")
    
    # Toggle for file upload
    if st.checkbox("Show File Loaders", key="show_richardson_files"):
        st.info("Upload .frp or .csv files to automatically populate the values above.")
        r_col1, r_col2, r_col3 = st.columns(3)
        
        def load_value_from_file(uploaded_file):
            if uploaded_file is None:
                return None
            
            try:
                # Save to temp file to reuse existing parser logic which expects a Path
                # or modify parser to accept string content.
                # Since parser uses 'read_text', let's just write to a temp file.
                suffix = Path(uploaded_file.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = Path(tmp.name)
                
                # Use the parser
                # We need to decide what to extract. CL or CD?
                # Let's check file name or just return both and let user pick? 
                # For now, let's look for CL first, then CD.
                
                # Import parser here if needed, or use existing `parse_force_report`
                from extraction.data_extractor import parse_force_report
                result = parse_force_report(tmp_path)
                
                # Cleanup
                os.unlink(tmp_path)
                
                if result:
                    # Heuristic: Prefer CL, then CD
                    if result.get("CL") is not None:
                        return result["CL"]
                    elif result.get("CD") is not None:
                        return result["CD"]
                return None
            except Exception as e:
                st.error(f"Error reading file: {e}")
                return None

        with r_col1:
            f_c = st.file_uploader("Coarse Result", type=["frp", "csv", "txt"], key="file_c")
            if f_c:
                val = load_value_from_file(f_c)
                if val is not None:
                    # Update session state for the number input if not set manually recently?
                    # Streamlit widgets don't easy update from code unless using keys in session state.
                    # We can use st.session_state['v_coarse'] = val
                    st.session_state['v_coarse'] = val
                    st.success(f"Loaded: {val:.6f}")
        
        with r_col2:
            f_m = st.file_uploader("Medium Result", type=["frp", "csv", "txt"], key="file_m")
            if f_m:
                val = load_value_from_file(f_m)
                if val is not None:
                    st.session_state['v_medium'] = val
                    st.success(f"Loaded: {val:.6f}")
                    
        with r_col3:
            f_f = st.file_uploader("Fine Result", type=["frp", "csv", "txt"], key="file_f")
            if f_f:
                val = load_value_from_file(f_f)
                if val is not None:
                    st.session_state['v_fine'] = val
                    st.success(f"Loaded: {val:.6f}")
            


165b3bb337f7b527ffe7eff311f52b5f37ab6252
    if st.button("Calculate Convergence"):
        if n_f <= n_m or n_m <= n_c:
            st.warning("Ensure cell counts follow: Fine > Medium > Coarse")
        else:
            results = calculate_richardson(n_f, v_f, n_m, v_m, n_c, v_c, dimension)
            
            if "error" in results:
                st.error(f"Error: {results['error']}")
            elif "warning" in results:
                st.warning(results['warning'])
            else:
                st.success("Calculation Successful")
                
                # Metrics
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Order of Accuracy (p)", f"{results['p']:.4f}")
                c2.metric("Extrapolated Value", f"{results['extrapolated']:.6f}")
                c3.metric("GCI (Fine)", f"{results['gci_fine']:.2f} %")
                c4.metric("Asymptotic Range", f"{results['alpha']:.4f}", help="Should be close to 1.0")
                
                st.markdown("---")
                st.latex(r"f_{exact} \approx f_{fine} + \frac{f_{fine} - f_{medium}}{r_{21}^p - 1}")
                st.info(f"Refinement Ratio (Fine/Medium): {results['r21']:.2f} | (Medium/Coarse): {results['r32']:.2f}")

                # Visualization
                fig = plot_richardson(n_c, v_c, n_m, v_m, n_f, v_f, results['extrapolated'], dimension)
 HEAD
                st.plotly_chart(fig, width='stretch')

# -----------------------------------------------------------------------------
# OpenFOAM Campaign Mode Logic
# -----------------------------------------------------------------------------
if mode == "OpenFOAM Campaign":
    st.header("OpenFOAM Campaign")
    st.markdown("Run a pure OpenFOAM sweep without Fluent or Multi-Fidelity optimization UI clutter.")
    st.info(
        f"Configured AoA sweep: {min_aoa:.1f} to {max_aoa:.1f} deg with {int(n_angles)} points at {velocity:.1f} m/s. "
        f"Work dir: `{of_work_dir}`"
    )
    st.caption("This mode is now isolated from Fluent and Multi-Fidelity controls.")

# -----------------------------------------------------------------------------
# Multi-Fi Optimization Mode Logic
# -----------------------------------------------------------------------------
if mode == "Multi-Fi Optimization":
    st.header("Multi-Fidelity Wing Optimization")
    st.markdown("""
        Finding the **Global Optimum** design using **Co-Kriging Bayesian Optimization**.
        - First, a broad survey is performed using **AVL (Low-Fi)**.
        - Then, the surrogate model is refined using targeted **OpenFOAM (High-Fi)** simulations.
    """)
    
    # Validation
    if not os.path.exists(AVL_PATH):
        st.error(f"❌ AVL Executable not found at {AVL_PATH}. Optimization cannot proceed.")
        st.stop()
    
    # 1. UI Setup (Status & Metrics)
    col_p, col_s = st.columns([2, 1])
    prog_bar = col_p.progress(0, text="Ready to start")
    status_msg = col_s.empty()
    
    m_col1, m_col2, m_col3 = st.columns(3)
    metric_cl = m_col1.empty()
    metric_ld = m_col2.empty()
    metric_iter = m_col3.empty()
    
    # 2. Results Layout
    tab_p, tab_l, tab_t = st.tabs(["📊 Performance Charts", "📋 Detailed Logs", "🔎 BO Transparency"])
    
    with tab_p:
        c1, c2 = st.columns(2)
        conv_chart = c1.empty()
        pareto_chart = c2.empty()
        best_design_view = st.container()
        sens_chart = st.empty()

    with tab_l:
        log_box = st.empty()
    with tab_t:
        st.markdown("Track how each suggested design changes parameters and performance.")
        trans_table = st.empty()
        trans_chart = st.empty()
    
    def _update_plots(optimizer, high_fi_indices):
        """Helper to update live charts in the dashboard."""
        if not optimizer._observations: return
        
        # 1. Convergence Plot (Best CLmax over High-Fi Iterations)
        high_fi_obs = [obs for obs in optimizer._observations if obs.fidelity == FIDELITY_HIGH]
        if high_fi_obs:
            cl_best_so_far = []
            max_cl = -1e9
            for obs in high_fi_obs:
                max_cl = max(max_cl, obs.y['CLmax'])
                cl_best_so_far.append(max_cl)
            
            conv_df = pd.DataFrame({
                'Iteration': range(1, len(cl_best_so_far) + 1),
                'Best CLmax': cl_best_so_far
            })
            
            import plotly.express as px
            fig_conv = px.line(conv_df, x='Iteration', y='Best CLmax', title='Optimization Convergence (High-Fi)', template='plotly_dark')
            fig_conv.update_traces(mode='lines+markers', marker=dict(size=10))
            conv_chart.plotly_chart(fig_conv, width='stretch')
            
            # 2. Pareto Front (CLmax vs L_D_max)
            cl_all = [obs.y['CLmax'] for obs in high_fi_obs]
            ld_all = [obs.y['L_D_max'] for obs in high_fi_obs]
            
            pareto_df = pd.DataFrame({
                'CLmax': cl_all,
                'L/D Max': ld_all,
                'Iteration': range(1, len(cl_all) + 1)
            })
            fig_pareto = px.scatter(pareto_df, x='CLmax', y='L/D Max', color='Iteration', 
                                    size_max=15, title='Pareto Search Space', template='plotly_dark')
            pareto_placeholder = pareto_chart.plotly_chart(fig_pareto, width='stretch')
            
            # Metrics
            best_idx = np.argmax(cl_all)
            metric_cl.metric("Best CLmax", f"{cl_all[best_idx]:.4f}", delta=f"{cl_all[best_idx] - cl_all[0]:.4f}" if len(cl_all) > 1 else None)
            metric_ld.metric("Best L/D Max", f"{ld_all[best_idx]:.2f}")
            
            # 3. Sensitivity Dashboard (from the Surrogate)
            try:
                sens_path = optimizer._runs_dir / "latest_sensitivity_dashboard.png" if hasattr(optimizer, '_runs_dir') else Path(of_work_dir) / "latest_sensitivity_dashboard.png"
                best_x = high_fi_obs[best_idx].X
                
                # Retrieve bounds & names (we force NACA 9 params currently)
                from parametric_CAD.geometry_validation import GeometryValidator
                sens_bounds = [tuple(b) for b in GeometryValidator.constrained_parameter_bounds(n_params=9)]
                sens_names = ['semi_span', 'taper', 'twist_tip', 'sweep', 'root_tc', 'root_mc', 'root_mcp', 'tip_tc', 'tip_mc']
                
                plot_sensitivity_analysis(optimizer, best_x, sens_bounds, sens_names, str(sens_path))
                if sens_path.exists():
                    sens_chart.image(str(sens_path), caption="Sensitivity of Performance to Parameters (Surrogate Prediction)", use_container_width=True)
            except Exception as e:
                print(f"Warning: Failed to generate sensitivity graph: {e}")

    def _format_top_param_changes(x_prev, x_new, names, top_n=4):
        if x_prev is None or x_new is None:
            return "N/A"
        delta = np.abs(np.array(x_new) - np.array(x_prev))
        if len(delta) == 0:
            return "N/A"
        idx_sorted = np.argsort(-delta)[:top_n]
        entries = [f"{names[i]}:{(x_new[i]-x_prev[i]):+.4f}" for i in idx_sorted]
        return ", ".join(entries)

    def _quality_tag(delta_cl, delta_ld):
        if delta_cl > 0 and delta_ld >= 0:
            return "Good"
        if delta_cl < 0 and delta_ld < 0:
            return "Bad"
        return "Mixed"

    # 3. Execution
    if st.button("🚀 Start Optimization Campaign", type="primary", width='stretch'):
        # Setup Logger Mock (to update UI log_box)
        logs = []
        bo_trace = []
        
        # Optimization Workspace
        base_dir = Path(of_work_dir) / f"bo_opt_{int(time.time())}"
        base_dir.mkdir(parents=True, exist_ok=True)
        backup_csv_path = base_dir / "bo_trace_backup.csv"

        def ui_log(msg):
            logs.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
            log_box.code("\n".join(logs[-15:]))

        def push_trace(stage, iter_label, x_prev, x_new, prev_res, new_res):
            delta_cl = (new_res.get("CLmax", 0.0) - prev_res.get("CLmax", 0.0)) if prev_res else np.nan
            delta_ld = (new_res.get("L_D_max", 0.0) - prev_res.get("L_D_max", 0.0)) if prev_res else np.nan
            row = {
                "stage": stage,
                "iter": iter_label,
                "CLmax": round(float(new_res.get("CLmax", 0.0)), 4),
                "L_D_max": round(float(new_res.get("L_D_max", 0.0)), 3),
                "dCLmax": round(float(delta_cl), 4) if not np.isnan(delta_cl) else np.nan,
                "dL_D_max": round(float(delta_ld), 3) if not np.isnan(delta_ld) else np.nan,
                "effect": _quality_tag(delta_cl, delta_ld) if prev_res else "Baseline",
                "param_changes": _format_top_param_changes(x_prev, x_new, param_names),
            }
            if x_new is not None:
                for i, p_name in enumerate(param_names):
                    row[p_name] = round(float(x_new[i]), 6)
            
            bo_trace.append(row)
            df_trace = pd.DataFrame(bo_trace)
            trans_table.dataframe(df_trace, width='stretch')
            
            try:
                df_trace.to_csv(backup_csv_path, index=False)
            except Exception as e:
                ui_log(f"Warning: failed to save backup CSV: {e}")
                
            if len(df_trace) > 1:
                fig_delta = px.line(
                    df_trace.dropna(subset=["dCLmax", "dL_D_max"]),
                    x="iter",
                    y=["dCLmax", "dL_D_max"],
                    markers=True,
                    title="Per-Iteration Performance Delta",
                    template="plotly_dark"
                )
                trans_chart.plotly_chart(fig_delta, width='stretch')
            
        ui_log("Initializing Multi-Fidelity Campaign...")
        
        # Solver & Mesh Config from Sidebar
        mesh_settings = {'nx': of_nx, 'ny': of_ny, 'nz': of_nz, 'ref_min': of_ref_min, 'ref_max': of_ref_max}
        solver_settings = {'end_time': of_end_time}
        
        # Force 9-parameter mode (NACA) for now.
        n_params_active = 9
        param_bounds = get_conservative_bounds(n_params=n_params_active)
        param_names = [
            'semi_span', 'taper', 'twist_tip', 'sweep',
            'root_tc', 'root_mc', 'root_mcp', 'tip_tc', 'tip_mc'
        ]
        
        optimizer = WingOptimizer(param_bounds, param_names)
        evaluator = MultiFidelityEvaluator(
            of_runs_dir=base_dir, 
            n_cores=of_n_cores,
            mesh_settings=mesh_settings,
            solver_settings=solver_settings,
            target_area=area
        )
        
        total_steps = int(n_low) + 1 + int(n_iter)
        current_step = 0
        
        # ======
        # Phase A: low-Fi DOE (AVL Phase)
        # ======
        ui_log(f"=== Starting DOE (Low-Fidelity, n={n_low}) ===")
        high_fi_obs_indices = []
        
        for count in range(int(n_low)):
            prog_bar.progress(current_step / total_steps, text=f"Stage 1/3: Low-Fi DOE Sample {count+1}/{n_low}")
            metric_iter.metric("Current Stage", "AVL DOE", f"{count+1}/{n_low}")
            
            x_raw = np.random.uniform(
                [b[0] for b in param_bounds],
                [b[1] for b in param_bounds],
                n_params_active
            )
            x_final, res = evaluate_with_tweaks(evaluator, x_raw, param_bounds, FIDELITY_LOW)
            
            if res:
                metrics_dict = {m: np.array([res[m]]) for m in optimizer.metrics if res.get(m) is not None}
                if metrics_dict:
                    optimizer.add_observations(x_final.reshape(1, -1), metrics_dict, fidelity=FIDELITY_LOW)
                ui_log(f"  DOE Sample {count+1} Success: CLmax={res.get('CLmax', 0):.3f}")
            else:
                ui_log(f"  DOE Sample {count+1} Failed Validation, retrying...")
                
            current_step += 1

        # ======
        # Phase B: High-Fi Initial Seed (OpenFOAM)
        # ======
        ui_log("=== Starting High-Fi Seed (Best Low-Fi) ===")
        prog_bar.progress(current_step / total_steps, text="Stage 2/3: High-Fi Initial Seed")
        metric_iter.metric("Current Stage", "OpenFOAM Initial Seed")
        
        if len(optimizer._observations) > 0:
            cl_low = [obs.y['CLmax'] for obs in optimizer._observations if obs.fidelity == FIDELITY_LOW]
            if cl_low:
                best_low_idx = np.argmax(cl_low)
                x_high = optimizer._observations[best_low_idx].X
                
                # In MultiFidelityEvaluator, evaluate(FIDELITY_HIGH) runs OpenFOAM
                # We need to ensure paths match the sidebar.
                res_h = evaluator.evaluate(x_high, FIDELITY_HIGH)
                if res_h:
                    metrics_dict = {m: np.array([res_h[m]]) for m in optimizer.metrics if res_h.get(m) is not None}
                    if metrics_dict:
                        optimizer.add_observations(x_high.reshape(1, -1), metrics_dict, fidelity=FIDELITY_HIGH)
                    ui_log(f"  Initial Seed Complete: CLmax={res_h.get('CLmax', 0):.3f}, L/D={res_h.get('L_D_max', 0):.2f}")
                    push_trace("seed", "seed-1", None, x_high, None, res_h)
                    _update_plots(optimizer, high_fi_obs_indices)
        
        current_step += 1

        # ======
        # Phase C: Bayesian Optimization Loop (OpenFOAM)
        # ======
        ui_log(f"=== Starting Bayesian Optimization Loop (iters={n_iter}) ===")
        for i in range(int(n_iter)):
            prog_bar.progress(current_step / total_steps, text=f"Stage 3/3: BO Iteration {i+1}/{n_iter}")
            metric_iter.metric("Current Stage", "Bayesian Iteration", f"{i+1}/{n_iter}")
            
            # Validation wrapper for acquisition function
            def is_design_valid_app(x: np.ndarray) -> bool:
                if len(x) == 9:
                    return is_relaxed_naca9_design(x, target_area=area)
                return is_physically_meaningful_design(x, target_area=area, param_bounds=param_bounds)

            ui_log(f"  Acquisition Loop {i+1}... (Constrained Differential Evolution Search)")
            next_x_raw = optimizer.suggest_next_sample(method="PI", constraint_callback=is_design_valid_app)
            prev_high = [obs for obs in optimizer._observations if obs.fidelity == FIDELITY_HIGH]
            prev_obs = prev_high[-1] if prev_high else None
            prev_x = prev_obs.X if prev_obs is not None else None
            prev_res = prev_obs.y if prev_obs is not None else None
            if prev_x is not None:
                next_x_raw = conservative_candidate(next_x_raw, param_bounds, x_anchor=prev_x)
                ui_log(
                    f"  Candidate stabilization: normalized move={_max_normalized_step(prev_x, next_x_raw, param_bounds):.3f}"
                )
            
            ui_log(f"  Running high-fidelity OpenFOAM for suggested design...")
            x_final, res = evaluate_with_tweaks(evaluator, next_x_raw, param_bounds, FIDELITY_HIGH)
            
            if res:
                metrics_dict = {m: np.array([res[m]]) for m in optimizer.metrics if res.get(m) is not None}
                if metrics_dict:
                    optimizer.add_observations(x_final.reshape(1, -1), metrics_dict, fidelity=FIDELITY_HIGH)
                ui_log(f"  BO {i+1}/{n_iter} Success: CLmax={res.get('CLmax', 0):.3f}, L/D={res.get('L_D_max', 0):.2f}")
                push_trace("bo", f"bo-{i+1}", prev_x, x_final, prev_res, res)
                _update_plots(optimizer, high_fi_obs_indices)
            else:
                ui_log(f"  BO {i+1}/{n_iter} failed to salvage design.")
            
            current_step += 1

        prog_bar.progress(1.0, text="Campaign Complete!")
        ui_log("Optimization Campaign Demo Complete!")
        st.balloons()
        
        # Save Best Design Report
        st.divider()
        st.subheader("Final Optimized Design")
        best_high_fi = [obs for obs in optimizer._observations if obs.fidelity == FIDELITY_HIGH]
        if best_high_fi:
            best_idx = np.argmax([obs.y['CLmax'] for obs in best_high_fi])
            best_obs = best_high_fi[best_idx]
            
            c1, c2 = st.columns(2)
            c1.json(best_obs.y)
            
            df_final = pd.DataFrame([obs.y for obs in best_high_fi])
            csv = df_final.to_csv(index=False).encode('utf-8')
            st.download_button("Download Optimization Results (CSV)", data=csv, file_name="multi_fi_optimized_results.csv", mime="text/csv")

                st.plotly_chart(fig, use_container_width=True)
165b3bb337f7b527ffe7eff311f52b5f37ab6252
    