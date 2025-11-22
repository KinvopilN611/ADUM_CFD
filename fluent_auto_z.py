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
CASES_DIR = Path(r"D:\ADUM\Aoa\boundary_select")
OUTPUT_DIR = Path(r"D:\ADUM\Aoa\boundary_select\Data")
JOURNAL_DIR = Path(r"D:\ADUM\Aoa\boundary_select")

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
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cl_conv active yes report-defs cl stop-criterion 0.0001")',
        '(ti-menu-load-string "solve/report-definitions/add cd drag force-vector 1 0 0 thread-names fluid:1 wing")',
        '(ti-menu-load-string "solve/report-plots add cd active yes report-defs cd")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cd_conv active yes report-defs cd stop-criterion 0.0001")',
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
                f'(ti-menu-load-string "report/reference-values area  0.3889")',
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
                    f'(ti-menu-load-string "report/reference-values area  0.3889")',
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
                f'(ti-menu-load-string "report/reference-values area  0.3889")',
                f'(ti-menu-load-string "report/reference-values length 0.4")',
                f'(ti-menu-load-string "solve/initialize hyb-initialization")',
                f'(ti-menu-load-string "solve/iterate {ITERATIONS}")',
                f'(ti-menu-load-string "report/forces/wall-forces yes {report_cos:.3f} 0 {report_sin:.3f} yes {cd_file.as_posix()}")',
                f'(ti-menu-load-string "report/forces/wall-forces yes {-report_sin:.3f} 0 {report_cos:.3f} yes {cl_file.as_posix()}")',
                ""
            ]
            
    lines.append(f'(ti-menu-load-string "file/write-case-data {case_path.as_posix()}")')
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
#   FORCE EXTRACTOR — PRESERVES NEGATIVE AoA
# ============================================================

FORCE_REGEX = re.compile(
    r"Forces - Direction Vector.*?Net.*?$", re.DOTALL | re.MULTILINE
)

ZONE_REGEX = re.compile(
    r"(?P<zone>fluid:1|wing)\s+"
    r"(?P<pN>[-0-9.eE+]+)\s+(?P<vN>[-0-9.eE+]+)\s+(?P<tN>[-0-9.eE+]+)\s+"
    r"(?P<pC>[-0-9.eE+]+)\s+(?P<vC>[-0-9.eE+]+)\s+(?P<tC>[-0-9.eE+]+)"
)


def parse_force_report(filepath: Path):
    text = filepath.read_text(encoding="utf-8", errors="ignore")

    block = FORCE_REGEX.search(text)
    if not block:
        return None

    block = block.group()
    zones = {}

    for m in ZONE_REGEX.finditer(block):
        z = m.group("zone")
        zones[z] = {
            "Pressure_N": float(m.group("pN")),
            "Viscous_N":  float(m.group("vN")),
            "Total_N":    float(m.group("tN")),
            "Pressure_C": float(m.group("pC")),
            "Viscous_C":  float(m.group("vC")),
            "Total_C":    float(m.group("tC")),
        }

    # AoA from filename — preserves negative sign
    aoa_match = re.search(r"aoa[_=-]+(-?\d+)", filepath.stem)
    aoa = float(aoa_match.group(1)) if aoa_match else None

    return {
        "AoA": aoa,
        "Lift_N": zones.get("wing", {}).get("Total_N", None),
        "CL": zones.get("wing", {}).get("Total_C", None),
        "Drag_N": zones.get("fluid:1", {}).get("Total_N", None),
        "CD": zones.get("fluid:1", {}).get("Total_C", None),
        "File": filepath.name
    }


def extract_all_frp(folder):
    rows = []
    for f in sorted(Path(folder).glob("*.frp")):
        parsed = parse_force_report(f)
        if parsed:
            rows.append(parsed)
    if not rows:
        return None
    # No grouping — keep all rows distinct
    return pd.DataFrame(rows).sort_values("AoA")


# ============================================================
#                           MAIN
# ============================================================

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