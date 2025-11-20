import re
import pandas as pd
from pathlib import Path
import math

def safe_float(token: str) -> float:
    """Convert string to float, stripping parentheses if present."""
    return float(token.strip("()"))

def extract_wing_values(lines, table_marker):
    """Find the wing row after a given table marker."""
    capture = False
    for line in lines:
        if table_marker in line:
            capture = True
            continue
        if capture and line.strip().startswith("wing"):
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
        "CL_top": None,
        "CL_bottom": None,
        "CD_top": None,
        "CD_bottom": None,
    }

    # AoA from filename
    aoa_match = re.search(r"aoa[_=-]+(-?\d+\.?\d*)", filepath.stem)
    if aoa_match:
        result["AoA_deg"] = float(aoa_match.group(1))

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

    # Extract from upper table
    pressC, totC = extract_wing_values(lines, '"Force Report"')
    if totC is not None:
        if filepath.name.lower().startswith("cl_"):
            result["CL_top"] = totC
        elif filepath.name.lower().startswith("cd_"):
            result["CD_top"] = totC

    # Extract from lower table
    pressC, totC = extract_wing_values(lines, "Forces - Direction Vector")
    if totC is not None:
        if filepath.name.lower().startswith("cl_"):
            result["CL_bottom"] = totC
        elif filepath.name.lower().startswith("cd_"):
            result["CD_bottom"] = totC

    # Debug output
    print(f"Parsed {filepath.name} → AoA(file): {result['AoA_deg']}, AoA(reported): {result['AoA_reported']}, CL_top: {result['CL_top']}, CL_bottom: {result['CL_bottom']}, CD_top: {result['CD_top']}, CD_bottom: {result['CD_bottom']}")

    return result


def process_folder(folder_path):
    folder = Path(folder_path)
    results = []

    for file in sorted(folder.glob("*.frp")):
        parsed = parse_force_report(file)
        results.append(parsed)

    # No grouping — keep all rows distinct
    df = pd.DataFrame(results).sort_values("AoA_deg")
    return df

if __name__ == "__main__":
    print("=== Fluent .FRP Force Report Extractor ===")
    folder = input("Folder to process: ").strip()
    df = process_folder(folder)
    if df is not None:
        print(df)
        out = Path(folder) / "all_forces_summary_real_1.csv"
        df.to_csv(out, index=False)
        print(f"\n✅ Saved summary to: {out}")
