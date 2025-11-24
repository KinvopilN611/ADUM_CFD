# ======================================================================
# Verzija pri kateri se Z+ in Z- ploskvi spreminjata glede na smer vtoka
# ======================================================================

import math
import subprocess
import time
import re
import pandas as pd
from pathlib import Path
import datetime

# ========================== CONFIG ==========================
FLUENT_PATH = r"D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\fluent.exe"
CASES_DIR = Path(r"D:\ADUM\Aoa\23_11_2025")
OUTPUT_DIR = Path(r"D:\ADUM\Aoa\23_11_2025\data")
JOURNAL_DIR = Path(r"D:\ADUM\Aoa\23_11_2025\journal")

MIN_AOA = -5
MAX_AOA = 25
N_ANGLES = 31
VELOCITY = 20.0
ITERATIONS = 150
N_CORES = 4
# ============================================================

JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_case_name(case_path: Path) -> str:
    raw = case_path.name
    return re.sub(r"(\.cas(\.h5)?|\.h5)$", "", raw, flags=re.IGNORECASE)


def generate_multi_aoa_journal(case_path):
    case_path = Path(case_path)
    case_name = clean_case_name(case_path)
    journal_path = JOURNAL_DIR / f"{case_name}_aoa_sweep.jou"

    aoa_values = [
        MIN_AOA + i * (MAX_AOA - MIN_AOA) / (N_ANGLES - 1)
        for i in range(N_ANGLES)
    ]

    lines = [
        "; ===============================================================",
        f"; AoA Sweep Journal for case: {case_name}",
        "; ===============================================================",
        f'(ti-menu-load-string "file/read-case {case_path.as_posix()}")',
        '(ti-menu-load-string "report/reference-values/compute/velocity-inlet inlet")',
        "; ---- Initial report definitions ----",
        '(ti-menu-load-string "solve/report-definitions/add cl lift force-vector 0 0 1 thread-names fluid:1 wing")',
        '(ti-menu-load-string "solve/report-plots add cl active yes report-defs cl")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cl_conv active yes report-defs cl stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5")',
        '(ti-menu-load-string "solve/report-definitions/add cd drag force-vector 1 0 0 thread-names fluid:1 wing")',
        '(ti-menu-load-string "solve/report-plots add cd active yes report-defs cd")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cd_conv active yes report-defs cd stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5")',
        '(ti-menu-load-string "solve/monitors/residual convergence-criteria 0.0001 0.0001 0.0001 0.0001 0.0001 0.0001")',
        ""
    ]

    for aoa in aoa_values:
        rad = math.radians(aoa)
        vx = VELOCITY * math.cos(rad)
        vz = VELOCITY * math.sin(rad)
        report_cos = math.cos(rad)
        report_sin = math.sin(rad)

        label = f"aoa_{int(round(aoa))}".replace("+", "")

        cd_file = OUTPUT_DIR / f"cd_{case_name}_{label}.frp"
        cl_file = OUTPUT_DIR / f"cl_{case_name}_{label}.frp"
        yplus_file = OUTPUT_DIR / f"yplus_{case_name}_{label}.frp"
        if aoa > 5:
            lines += [
                f"; ---- AoA = {aoa:.1f} deg ----",
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z- velocity-inlet")',
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall velocity-inlet")',
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z_ pressure-outlet")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet inlet no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z- no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/pressure-outlet wall_z_ yes no 0 no yes no no yes 5 10 yes no no no")',
                f'(ti-menu-load-string "solve/report-definitions/edit cd force-vector {report_cos:.3f} 0 {report_sin:.3f}")',
                f'(ti-menu-load-string "solve/report-definitions/edit cl force-vector {-report_sin:.3f} 0 {report_cos:.3f}")',
                f'(ti-menu-load-string "report/reference-values density 1.225")',
                f'(ti-menu-load-string "report/reference-values velocity 20.0")',
                f'(ti-menu-load-string "report/reference-values area  0.3877491")',
                f'(ti-menu-load-string "report/reference-values length 0.4")',
                f'(ti-menu-load-string "solve/initialize hyb-initialization")',
                f'(ti-menu-load-string "solve/iterate {ITERATIONS}")',
                f'(ti-menu-load-string "report/forces/wall-forces yes {report_cos:.3f} 0 {report_sin:.3f} yes {cd_file.as_posix()}")',
                f'(ti-menu-load-string "report/forces/wall-forces yes {-report_sin:.3f} 0 {report_cos:.3f} yes {cl_file.as_posix()}")',
                ""
        ]
        elif aoa < -5:
                lines += [
                    f"; ---- AoA = {aoa:.1f} deg ----",
                    f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z_ velocity-inlet")',
                    f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z- pressure-outlet")',
                    f'(ti-menu-load-string "define/boundary-conditions/zone-type wall velocity-inlet")',
                    f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet inlet no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                    f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z_ no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                    f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                    f'(ti-menu-load-string "define/boundary-conditions/pressure-outlet wall_z- yes no 0 no yes no no yes 5 10 yes no no no")',
                    f'(ti-menu-load-string "solve/report-definitions/edit cd force-vector {report_cos:.3f} 0 {report_sin:.3f}")',
                    f'(ti-menu-load-string "solve/report-definitions/edit cl force-vector {-report_sin:.3f} 0 {report_cos:.3f}")',
                    f'(ti-menu-load-string "report/reference-values density 1.225")',
                    f'(ti-menu-load-string "report/reference-values velocity 20.0")',
                    f'(ti-menu-load-string "report/reference-values area  0.3877491")',
                    f'(ti-menu-load-string "report/reference-values length 0.4")',
                    f'(ti-menu-load-string "solve/initialize hyb-initialization")',
                    f'(ti-menu-load-string "solve/iterate {ITERATIONS}")',
                    f'(ti-menu-load-string "report/forces/wall-forces yes {report_cos:.3f} 0 {report_sin:.3f} yes {cd_file.as_posix()}")',
                    f'(ti-menu-load-string "report/forces/wall-forces yes {-report_sin:.3f} 0 {report_cos:.3f} yes {cl_file.as_posix()}")',
                    ""
                ]
        else:
            lines += [
                f"; ---- AoA = {aoa:.1f} deg ----",
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z- velocity-inlet")',
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z_ velocity-inlet")',
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall velocity-inlet")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet inlet no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z_ no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z- no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "solve/report-definitions/edit cd force-vector {report_cos:.3f} 0 {report_sin:.3f}")',
                f'(ti-menu-load-string "solve/report-definitions/edit cl force-vector {-report_sin:.3f} 0 {report_cos:.3f}")',
                f'(ti-menu-load-string "report/reference-values density 1.225")',
                f'(ti-menu-load-string "report/reference-values velocity 20.0")',
                f'(ti-menu-load-string "report/reference-values area  0.3877491")',
                f'(ti-menu-load-string "report/reference-values length 0.4")',
                f'(ti-menu-load-string "solve/initialize hyb-initialization")',
                f'(ti-menu-load-string "solve/iterate {ITERATIONS}")',
                f'(ti-menu-load-string "report/forces/wall-forces yes {report_cos:.3f} 0 {report_sin:.3f} yes {cd_file.as_posix()}")',
                f'(ti-menu-load-string "report/forces/wall-forces yes {-report_sin:.3f} 0 {report_cos:.3f} yes {cl_file.as_posix()}")',
                ""
            ]

    lines.append(f'(ti-menu-load-string "report/surface-integrals area-weighted-avg fluid:1 wing y-plus yes {yplus_file.as_posix()}")')
    lines.append(f'(ti-menu-load-string "file/write-data {(case_path.parent / case_name).as_posix()}")')
    lines.append("(exit)")

    journal_path.write_text("\n".join(lines))
    print(f"Created journal: {journal_path.name}")
    return journal_path


def run_fluent(journal_file):
    print(f"\nRunning {journal_file.name} ...")
    start_time = time.time()

    cmd = [
        FLUENT_PATH,
        "3ddp",
        f"-t{N_CORES}",
        "-double",
        "-wait",
        "-i",
        str(journal_file)
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    log_path = journal_file.with_suffix(".log")
    with open(log_path, "w", encoding="utf-8") as log_file:
        for line in proc.stdout:   # stream output line by line
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            log_line = f"[{timestamp}] {line}"
            print(log_line, end="")        # show live progress with time
            log_file.write(log_line)       # save to log file

    proc.wait()
    elapsed = time.time() - start_time
    print(f"\nFinished: {journal_file.name} in {elapsed/60:.2f} minutes")


# ============================================================
#   FORCE EXTRACTOR
# ============================================================

def safe_float(token: str) -> float:
    """Convert string to float, stripping parentheses if present."""
    return float(token.strip("()"))

def extract_values(lines, table_marker, row_name="Net"):
    """Find the specified row after a given table marker."""
    capture = False
    for line in lines:
        if table_marker in line:
            capture = True
            continue
        if capture and line.strip().startswith(row_name):
            parts = line.split()
            if len(parts) >= 7:
                try:
                    pressC = safe_float(parts[4])
                    totC = safe_float(parts[6])
                    return pressC, totC
                except ValueError:
                    return None, None
    return None, None

def parse_force_report(filepath):
    lines = filepath.read_text(encoding="utf-8", errors="ignore").splitlines()

    result = {
        "Filename": filepath.name,
        "AoA_deg": None,          # from filename
        "AoA_reported": None,     # from Forces - Direction Vector
        "CL": None,
        "CD": None,
    }

    # AoA from filename
    # Pattern 1: aoa followed by optional separator (excluding -) and number
    aoa_match = re.search(r"aoa[_=]*(-?\d+\.?\d*)", filepath.stem, re.IGNORECASE)
    if aoa_match:
        result["AoA_deg"] = float(aoa_match.group(1))
    else:
        # Pattern 2: cl_ or cd_ followed by number (fallback)
        prefix_match = re.search(r"(?:cl|cd)[_=]*(-?\d+\.?\d*)", filepath.stem, re.IGNORECASE)
        if prefix_match:
            result["AoA_deg"] = float(prefix_match.group(1))

    # AoA from Forces - Direction Vector
    for line in lines:
        if line.strip().startswith("Forces - Direction Vector"):
            vec_match = re.search(r"\(([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\)", line)
            if vec_match:
                x = float(vec_match.group(1))
                z = float(vec_match.group(3))
                angle = math.degrees(math.atan2(z, x))
                result["AoA_reported"] = angle
            break

    # Extract values - prioritize "Forces - Direction Vector" and "Net" row
    pressC, totC = extract_values(lines, "Forces - Direction Vector", "Net")
    
    if totC is None:
        pressC, totC = extract_values(lines, '"Force Report"', "Net")

    if totC is not None:
        if filepath.name.lower().startswith("cl_"):
            result["CL"] = totC
        elif filepath.name.lower().startswith("cd_"):
            result["CD"] = totC

    return result

def extract_all_frp(folder):
    folder = Path(folder)
    print(f"Looking for .frp files in {folder}...")
    files = sorted(folder.glob("*.frp"))
    print(f"Found {len(files)} .frp files.")
    
    results = []
    for file in files:
        parsed = parse_force_report(file)
        if parsed["AoA_deg"] is not None and (parsed["CL"] is not None or parsed["CD"] is not None):
            results.append(parsed)
        else:
            print(f"Skipping {file.name}: AoA={parsed['AoA_deg']}, CL={parsed['CL']}, CD={parsed['CD']}")

    if not results:
        print("No valid results extracted.")
        return None

    # Group by AoA and merge rows
    df = pd.DataFrame(results)
    df = df.groupby("AoA_deg", as_index=False).first()
    
    return df


def main():
    case_files = sorted(CASES_DIR.glob("*.cas*"))
    if not case_files:
        print("No case files.")
        return

    for case_file in case_files:
        journal = generate_multi_aoa_journal(case_file)
        run_fluent(journal)

    print("\nExtracting...")
    df = extract_all_frp(OUTPUT_DIR)

    if df is not None:
        out = OUTPUT_DIR / "all_forces_summary.csv"
        df.to_csv(out, index=False)
        print(f"Saved: {out}")
    else:
        print("No FRP data found.")

    print("\nCompleted!")


if __name__ == "__main__":
    main()