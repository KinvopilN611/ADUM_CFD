import os
import math
import re
import subprocess
import pandas as pd
from pathlib import Path
import time
import signal


# ========================== CONFIGURATION ==========================
FLUENT_PATH = r"D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\fluent.exe"  # adjust version if needed
BASE_CASE = r"D:/ADUM/Aoa/Aoa_500k/Aoa_500k.cas.h5"
OUTPUT_DIR = Path(r"D:\ADUM\Aoa\Aoa_500k\data_500k")
JOURNAL_DIR = Path(r"D:\ADUM\Aoa\Aoa_Auto\journals")
N_CORES = 4
ITERATIONS = 4
VELOCITY = 20.0
WING_NAME = "wing"

MIN_AOA = -2
MAX_AOA = 2
N_ANGLES = 4
# ==================================================================

# === Ensure directories exist ===
JOURNAL_DIR.mkdir(exist_ok=True, parents=True)
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# === Generate all AoA journals ===
def generate_journal(aoa):
    rad = math.radians(-aoa)
    vx = VELOCITY * math.cos(rad)
    vy = VELOCITY * math.sin(rad)
    case_name = f"aoa_{aoa:+.0f}".replace("+", "")
    jou_path = JOURNAL_DIR / f"{case_name}.jou"

    cl_file = OUTPUT_DIR / f"cl_{case_name}.frp"
    cd_file = OUTPUT_DIR / f"cd_{case_name}.frp"
    cas_file = OUTPUT_DIR / f"{case_name}.cas"

    journal = f"""
(ti-menu-load-string "file/read-case {BASE_CASE}")
(ti-menu-load-string "define/boundary-conditions/velocity-inlet inlet no yes yes no 0 yes no {vx:.3f} no {vy:.3f} no 0 no no yes 5 10")
(ti-menu-load-string "solve/initialize/initialize-flow")
(ti-menu-load-string "solve/iterate {ITERATIONS}")
(ti-menu-load-string "report/forces/wall-forces yes 1 0 0 yes {cd_file}")
(ti-menu-load-string "report/forces/wall-forces yes 0 0 1 yes {cl_file}")
(exit)
"""
    jou_path.write_text(journal)
    return jou_path

# === Run Fluent headlessly ===
def run_fluent(journal_file):
    print(f"\nRunning {journal_file.name} ...")

    cmd = [
        FLUENT_PATH,
        "3d",
        "-t" + str(N_CORES),
        "-g",
        "-double",
        "-wait",
        "-i",
        str(journal_file)
    ]

    # launch fluent
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    try:
        # wait up to 15 min per case
        stdout, stderr = proc.communicate(timeout=900)
        log_path = journal_file.with_suffix(".log")
        log_path.write_text(stdout)
        print(f"Finished: {journal_file.name}")

    except subprocess.TimeoutExpired:
        print(f"Timeout: {journal_file.name} exceeded 15 min — forcing exit…")
        # try to terminate nicely first
        proc.send_signal(signal.CTRL_BREAK_EVENT)
        time.sleep(3)
        proc.kill()

    finally:
        # make sure no fluent process is left running
        os.system("taskkill /F /IM fluent.exe >nul 2>&1")
        os.system("taskkill /F /IM fluentmpi* >nul 2>&1")
        time.sleep(5)  # small delay before next AoA

# === Extract forces from all .frp files ===
def parse_force_report(filepath):
    text = filepath.read_text(encoding="utf-8", errors="ignore")
    pattern = re.compile(
        r"wing\s+\([^)]+\)\s+\([^)]+\)\s+\(([^)]+)\)\s+\([^)]+\)\s+\([^)]+\)\s+\(([^)]+)\)",
        re.MULTILINE
    )
    match = pattern.search(text)
    if not match:
        return None

    total_forces = [float(x) for x in match.group(1).split()]
    total_coeffs = [float(x) for x in match.group(2).split()]

    drag_force, lift_force = total_forces[0], total_forces[1]
    cd, cl = total_coeffs[0], total_coeffs[1]
    aoa_match = re.search(r"aoa[_=-]*(-?\d+\.?\d*)", filepath.stem, re.IGNORECASE)
    aoa = float(aoa_match.group(1)) if aoa_match else None

    return {"Filename": filepath.name, "AoA_deg": aoa, "Lift_Force_N": lift_force,
            "Drag_Force_N": drag_force, "CL": cl, "CD": cd}

def extract_all_frp(folder):
    results = []
    for file in sorted(Path(folder).glob("*.frp")):
        parsed = parse_force_report(file)
        if parsed:
            results.append(parsed)
    if not results:
        return None
    return pd.DataFrame(results).sort_values(by="AoA_deg")

# === Main routine ===
if __name__ == "__main__":
    print("=== Fluent AoA Automation Pipeline ===")

    aoa_values = [MIN_AOA + i * (MAX_AOA - MIN_AOA) / (N_ANGLES - 1) for i in range(N_ANGLES)]

    for aoa in aoa_values:
        journal = generate_journal(aoa)
        run_fluent(journal)
        time.sleep(5)

    print("\nExtracting .frp data...")
    df = extract_all_frp(OUTPUT_DIR)
    if df is not None:
        summary_path = OUTPUT_DIR / "all_forces_summary.csv"
        df.to_csv(summary_path, index=False)
        print(f"Summary saved to: {summary_path}")
    else:
        print("No .frp data found.")
