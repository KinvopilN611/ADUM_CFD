import streamlit as st
import json
import os

from journaling.journal_generator import generate_journal
from automation.fluent_runner import run_fluent
from extraction.data_extractor import extract_forces
from visualization.plotter import plot_cl_cd

# Load settings
with open("config/settings.json") as f:
    settings = json.load(f)

st.title("CFD Automation App (Fluent + Streamlit)")
st.write("Automatically run simulations, extract data, and generate plots.")

# UI Inputs
aoa = st.slider("Angle of Attack (deg)", -10, 30, 5)
vel = st.slider("Velocity (m/s)", 5, 100, 30)

mesh_path = st.text_input("Mesh file path", settings["default_mesh"])
fluent_path = st.text_input("Fluent executable path", settings["fluent_path"])

run_btn = st.button("Run Simulation")

if run_btn:
    st.write("### 1. Generating Journal File...")
    journal_file = generate_journal(
        aoa=aoa,
        velocity=vel,
        mesh_path=mesh_path,
        output_dir=settings["raw_output"]
    )
    st.success(f"Journal created: {journal_file}")

    st.write("### 2. Running Fluent...")
    try:
        output = run_fluent(journal_file, fluent_path=fluent_path)
        st.success("Fluent completed successfully.")
    except Exception as e:
        st.error(f"Fluent failed: {e}")
        st.stop()

    st.write("### 3. Extracting Data...")
    df = extract_forces(settings["raw_output"])
    st.write(df)

    st.write("### 4. Plotting Results...")
    fig = plot_cl_cd(df)
    st.pyplot(fig)

    st.success("Simulation pipeline completed!")