import math
import subprocess
import time
import re
import pandas as pd
from pathlib import Path

# ========================== CONFIG ==========================
FLUENT_PATH = r"D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\fluent.exe"
CASES_DIR = Path(r"D:\ADUM\Aoa\Aoa_500k")         # folder containing .cas/.cas.h5 files
OUTPUT_DIR = Path(r"D:\ADUM\Aoa\Aoa_500k\data_500k\Data_compensated")
JOURNAL_DIR = Path(r"D:\ADUM\Aoa\Aoa_Auto\journals")

MIN_AOA = -4
MAX_AOA = 20
N_ANGLES = 13          # must be >= 2
VELOCITY = 20.0
ITERATIONS = 50
N_CORES = 4
# ============================================================

JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_case_name(case_path: Path) -> str:
    """Return a clean base name for a case file, stripping common extensions."""
    raw = case_path.name  # preserves full filename
    # remove .cas, .cas.h5 or .h5 (case-insensitive)
    clean = re.sub(r"(\.cas(\.h5)?|\.h5)$", "", raw, flags=re.IGNORECASE)
    return clean


def generate_multi_aoa_journal(case_path):
    """Generate a Fluent journal that sweeps through all AoAs internally."""
    case_path = Path(case_path)
    case_name = clean_case_name(case_path)
    journal_path = JOURNAL_DIR / f"{case_name}_aoa_sweep.jou"

    # create angle list
    aoa_values = [
        MIN_AOA + i * (MAX_AOA - MIN_AOA) / (N_ANGLES - 1)
        for i in range(N_ANGLES)
    ]

    lines = [
        "; ===============================================================",
        f"; AoA Sweep Journal for case: {case_name}",
        "; ===============================================================",
        # quote the case path so spaces are safe; use forward slashes for fluent compatibility
        f'(ti-menu-load-string "file/read-case {case_path.as_posix()}")',
        '(ti-menu-load-string "report/reference-values/compute/velocity-inlet inlet")',
        ""
    ]

    for aoa in aoa_values:
        rad = math.radians(aoa)
        vx = VELOCITY * math.cos(rad)
        vz = VELOCITY * math.sin(rad)
        label = f"aoa_{int(round(aoa))}".replace("+", "")
        cd_file = OUTPUT_DIR / f"cd_{case_name}_{label}.frp"
        cl_file = OUTPUT_DIR / f"cl_{case_name}_{label}.frp"
        case_out = OUTPUT_DIR / f"{case_name}_{label}"

        lines += [
            f"; ---- AoA = {aoa:.1f} deg ----",
            f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet inlet no yes yes no 0 yes no {vx:.3f} no 0 no {vz:.3f} no no yes 5 10")',
            f'(ti-menu-load-string "report/reference-values density 1.225")',
            f'(ti-menu-load-string "report/reference-values velocity 20.0")',
            f'(ti-menu-load-string "report/reference-values area  0.3889")',
            f'(ti-menu-load-string "report/reference-values length 0.4")',
            f'(ti-menu-load-string "report/reference-values/compute/velocity-inlet inlet")',
            '(ti-menu-load-string "solve/initialize/initialize-flow")',
            f'(ti-menu-load-string "solve/iterate {ITERATIONS}")',
            f'(ti-menu-load-string "report/forces/wall-forces yes 1 0 0 yes {cd_file.as_posix()}")',
            f'(ti-menu-load-string "report/forces/wall-forces yes 0 0 1 yes {cl_file.as_posix()}")',
            ""
        ]
    lines.append(f'(ti-menu-load-string "file/write-case-data {case_out.as_posix()}")')
    lines.append("(exit)")

    journal_path.write_text("\n".join(lines))
    print(f"🧾 Created journal: {journal_path.name}")
    return journal_path


def run_fluent(journal_file):
    """Run Fluent headlessly for one case."""
    print(f"\n🌀 Running {journal_file.name} ...")

    cmd = [
        FLUENT_PATH,
        "3ddp",
        "-t" + str(N_CORES),
        "-double",
        "-wait",
        "-i",
        str(journal_file)
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    try:
        stdout, stderr = proc.communicate(timeout=3600)  # up to 1 hour per case
        log_path = journal_file.with_suffix(".log")
        log_path.write_text(stdout)
        print(f"✅ Finished: {journal_file.name}")
    except subprocess.TimeoutExpired:
        print(f"⚠️ Timeout for {journal_file.name}. Killing process...")
        proc.kill()
    finally:
        time.sleep(10)  # let Fluent license release fully


def parse_force_report(filepath):
    """Extract lift/drag and coefficients from Fluent force report."""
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

    return {
        "Filename": filepath.name,
        "AoA_deg": aoa,
        "Lift_Force_N": lift_force,
        "Drag_Force_N": drag_force,
        "CL": cl,
        "CD": cd
    }


def extract_all_frp(folder):
    """Combine all .frp files into one summary dataframe."""
    results = []
    for file in sorted(Path(folder).glob("*.frp")):
        parsed = parse_force_report(file)
        if parsed:
            results.append(parsed)
    if not results:
        return None
    return pd.DataFrame(results).sort_values(by="AoA_deg")


def main():
    case_files = sorted(CASES_DIR.glob("*.cas*"))
    if not case_files:
        print("❌ No .cas files found.")
        return

    for case_file in case_files:
        journal = generate_multi_aoa_journal(case_file)
        run_fluent(journal)

    print("\n📊 Extracting .frp data...")
    df = extract_all_frp(OUTPUT_DIR)
    if df is not None:
        summary_path = OUTPUT_DIR / "all_forces_summary.csv"
        df.to_csv(summary_path, index=False)
        print(f"✅ Summary saved to: {summary_path}")
    else:
        print("⚠️ No .frp data found.")
    print("\n🎯 All cases completed successfully! Check .frp results in:")
    print(f"    {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
