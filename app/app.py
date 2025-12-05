import streamlit as st
import json
import os
import sys
import pandas as pd
from pathlib import Path

# Add parent directory to path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from journaling.journal_generator import generate_aoa_journal, generate_vs_journal
from automation.fluent_runner import run_fluent
from extraction.data_extractor import process_folder, run_stall_detection
from visualization.plotter import plot_aoa_sweep, plot_velocity_sweep

# Page Config
st.set_page_config(page_title="Fluent Automation", layout="wide")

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
fluent_path = st.sidebar.text_input("Fluent Executable", settings.get("fluent_path", ""))
case_file = st.sidebar.text_input("Case File (.cas)", "")
output_dir = st.sidebar.text_input("Output Directory", settings.get("output_dir", ""))
journal_dir = st.sidebar.text_input("Journal Directory", settings.get("journal_dir", ""))

st.sidebar.subheader("Parameters")
if mode == "AoA Sweep":
    min_aoa = st.sidebar.number_input("Min AoA", value=settings.get("min_aoa", -5.0))
    max_aoa = st.sidebar.number_input("Max AoA", value=settings.get("max_aoa", 25.0))
    n_angles = st.sidebar.number_input("N Angles", value=settings.get("n_angles", 31))
    velocity = st.sidebar.number_input("Velocity (m/s)", value=settings.get("velocity", 20.0))
else:
    min_vel = st.sidebar.number_input("Min Velocity", value=10.0)
    max_vel = st.sidebar.number_input("Max Velocity", value=50.0)
    n_vel = st.sidebar.number_input("N Velocities", value=5)
    angle = st.sidebar.number_input("Angle of Attack (deg)", value=0.0)

iterations = st.sidebar.number_input("Iterations", value=settings.get("iterations", 150))
n_cores = st.sidebar.number_input("Cores", value=settings.get("n_cores", 4))
area = st.sidebar.number_input("Ref Area", value=settings.get("area", 0.3889))
length = st.sidebar.number_input("Ref Length", value=settings.get("chord", 0.4))

# Main Area
tab1, tab2 = st.tabs(["Simulation Control", "Results & Analysis"])

with tab1:
    st.subheader("Run Simulation")
    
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
                log_placeholder = st.empty()
                logs = []
                
                try:
                    for line in run_fluent(journal_path, fluent_path, n_cores):
                        logs.append(line)
                        # Update log window every few lines to avoid UI freeze
                        if len(logs) % 10 == 0:
                            log_placeholder.code("\n".join(logs[-20:])) # Show last 20 lines
                        # Plotting
                        df = process_folder(output_dir)
                        if mode == "AoA Sweep":
                            fig = plot_aoa_sweep(df)
                            st.pyplot(fig)
                        else:
                            fig = plot_velocity_sweep(df)
                            st.pyplot(fig)
                    
                    st.success("Fluent simulation completed!")
                    
                except Exception as e:
                    st.error(f"Fluent execution failed: {e}")
                    
            except Exception as e:
                st.error(f"Error: {e}")

with tab2:
    st.subheader("Results Analysis")
    
    if st.button("Load/Refresh Data"):
        if not output_dir:
            st.warning("Please specify output directory.")
        else:
            df = process_folder(output_dir)
            if df is not None:
                st.session_state['df'] = df
                st.success(f"Loaded {len(df)} data points.")
            else:
                st.warning("No data found in output directory.")

    if 'df' in st.session_state:
        df = st.session_state['df']
        st.dataframe(df)
        
        # Plotting
        if mode == "AoA Sweep":
            # Stall Detection
            stall_angle, error = run_stall_detection(df)
            if stall_angle:
                st.metric("Detected Stall Angle", f"{stall_angle:.2f} °")
            elif error:
                st.warning(f"Stall detection info: {error}")

            fig = plot_aoa_sweep(df, show_stall=True, stall_angle=stall_angle)
            st.pyplot(fig)
        else:
            fig = plot_velocity_sweep(df)
            st.pyplot(fig)
