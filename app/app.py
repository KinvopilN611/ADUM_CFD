import streamlit as st
import json
import os
import sys
import pandas as pd
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

# Add parent directory to path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from journaling.journal_generator import generate_aoa_journal, generate_vs_journal
from automation.fluent_runner import run_fluent
from extraction.data_extractor import process_folder, run_stall_detection, parse_force_report
from visualization.plotter import plot_aoa_sweep, plot_velocity_sweep

# Page Config
st.set_page_config(page_title="Fluent Automation", layout="wide")

# Helper functions for file picking
def pick_file(title="Select File", filetypes=(("All files", "*.*"),)):
    try:
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes('-topmost', 1)
        file_path = filedialog.askopenfilename(title=title, filetypes=filetypes)
        root.destroy()
        return file_path
    except Exception as e:
        st.error(f"Error selecting file: {e}")
        return None

def pick_folder(title="Select Folder"):
    try:
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes('-topmost', 1)
        folder_path = filedialog.askdirectory(title=title)
        root.destroy()
        return folder_path
    except Exception as e:
        st.error(f"Error selecting folder: {e}")
        return None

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
    st.session_state['fluent_path'] = settings.get("fluent_path", "")
if 'case_file' not in st.session_state:
    st.session_state['case_file'] = ""
if 'output_dir' not in st.session_state:
    st.session_state['output_dir'] = settings.get("output_dir", "")
if 'journal_dir' not in st.session_state:
    st.session_state['journal_dir'] = settings.get("journal_dir", "")

# Fluent Executable Picker
col1, col2 = st.sidebar.columns([3, 1])
with col1:
    fluent_path = st.text_input("Fluent Executable", st.session_state['fluent_path'], key="fluent_input")
with col2:
    if st.button("Browse", key="browse_fluent"):
        path = pick_file("Select Fluent Executable", (("Executables", "*.exe"), ("All files", "*.*")))
        if path:
            st.session_state['fluent_path'] = path
            st.rerun()

# Case File Picker
col1, col2 = st.sidebar.columns([3, 1])
with col1:
    case_file = st.text_input("Case File (.cas)", st.session_state['case_file'], key="case_input")
with col2:
    if st.button("Browse", key="browse_case"):
        path = pick_file("Select Case File", (("Fluent Case", "*.cas;*.cas.h5"), ("All files", "*.*")))
        if path:
            st.session_state['case_file'] = path
            st.rerun()

# Output Directory Picker
col1, col2 = st.sidebar.columns([3, 1])
with col1:
    output_dir = st.text_input("Output Directory", st.session_state['output_dir'], key="output_input")
with col2:
    if st.button("Browse", key="browse_output"):
        path = pick_folder("Select Output Directory")
        if path:
            st.session_state['output_dir'] = path
            st.rerun()

# Journal Directory Picker
col1, col2 = st.sidebar.columns([3, 1])
with col1:
    journal_dir = st.text_input("Journal Directory", st.session_state['journal_dir'], key="journal_input")
with col2:
    if st.button("Browse", key="browse_journal"):
        path = pick_folder("Select Journal Directory")
        if path:
            st.session_state['journal_dir'] = path
            st.rerun()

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
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                fig = plot_velocity_sweep(df)
                                st.plotly_chart(fig, use_container_width=True)
                        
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
