import streamlit as st
import json
import os
import sys
import pandas as pd
from pathlib import Path
from gui_utils import pick_file, pick_folder

# Add parent directory to path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from journaling.journal_generator import generate_aoa_journal, generate_vs_journal
from automation.fluent_runner import run_fluent
from extraction.data_extractor import process_folder, run_stall_detection, parse_force_report
from visualization.plotter import plot_aoa_sweep, plot_velocity_sweep, plot_richardson, plot_residuals
from analysis.richardson import calculate_richardson
from automation.output_parser import FluentOutputParser

# ... (rest of imports)

# ... (rest of app code until Tab 3)


# Load Settings
SETTINGS_PATH = Path("config/settings.json")
if SETTINGS_PATH.exists():
    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
else:
    settings = {}

st.title("Fluent Automation Controller")

# Sidebar - Mode Selection
mode = st.sidebar.radio("Select Mode", ["AoA Sweep", "Velocity Sweep"])

# Sidebar - Configuration
st.sidebar.header("Configuration")

# Initialize session state for paths if not exists
if 'fluent_path' not in st.session_state:
    st.session_state['fluent_path'] = settings.get("fluent_path", "D:\\Programi\\ANSYS Inc\\ANSYS Student\\v252\\fluent\\ntbin\\win64\\fluent.exe")
if 'case_file' not in st.session_state:
    st.session_state['case_file'] = ""
if 'output_dir' not in st.session_state:
    st.session_state['output_dir'] = settings.get("output_dir", "")
if 'journal_dir' not in st.session_state:
    st.session_state['journal_dir'] = settings.get("journal_dir", "")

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
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Generate Journal Only"):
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
                except Exception as e:
                    st.error(f"Error: {e}")
    
    with col2:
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
                    
                    # Layout for monitoring
                    monitor_col1, monitor_col2 = st.columns([1, 2])
                    with monitor_col1:
                        st.markdown("**Live Log**")
                        log_placeholder = st.empty()
                    with monitor_col2:
                         st.markdown("**Residuals**")
                         residual_plot_placeholder = st.empty()
                    
                    logs = []
                    parser = FluentOutputParser()
                    residuals_data = [] # List of dicts
                    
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
                        
                except Exception as e:
                    st.error(f"Error: {e}")

with tab2:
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
                st.plotly_chart(fig, use_container_width=True)
    