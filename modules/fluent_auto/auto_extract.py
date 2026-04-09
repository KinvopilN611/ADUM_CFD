import re
import pandas as pd
from pathlib import Path
import math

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
        "CL": None,
        "CD": None,
        "Velocity": None,
    }

    # Velocity from filename (vs_ pattern)
    vel_match = re.search(r"vs[_=]*(-?\d+\.?\d*)", filepath.stem, re.IGNORECASE)
    if vel_match:
        result["Velocity"] = float(vel_match.group(1))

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
    
    # Fallback to "Force Report" if not found (trying "Net" there too, or "wing" if "Net" fails?)
    # The user said "Force Report" gives wrong data, so maybe we should be careful.
    # But if "Forces - Direction Vector" is missing, we might have no choice.
    # Let's try "Net" in "Force Report" as fallback.
    if totC is None:
        pressC, totC = extract_values(lines, '"Force Report"', "Net")
        
    # If still None, maybe try "wing" as a last resort? 
    # For now, let's stick to "Net" as requested.

    if totC is not None:
        if filepath.name.lower().startswith("cl_"):
            result["CL"] = totC
        elif filepath.name.lower().startswith("cd_"):
            result["CD"] = totC

    # Fallback: If AoA_deg (from filename) is missing, use AoA_reported
    if result["AoA_deg"] is None and result["AoA_reported"] is not None:
        result["AoA_deg"] = result["AoA_reported"]

    # Debug output
    print(f"Parsed {filepath.name} → AoA: {result['AoA_deg']}, Vel: {result['Velocity']}, CL: {result['CL']}, CD: {result['CD']}")

    return result


def process_folder(folder_path):
    folder = Path(folder_path)
    results = []

    for file in sorted(folder.glob("*.frp")):
        parsed = parse_force_report(file)
        results.append(parsed)

    if not results:
        return None

    # Group by AoA and merge rows
    # We use 'first' to pick the non-null values for CL and CD
    df = pd.DataFrame(results)
    
    # If AoA_deg is missing, we can't group effectively, but let's assume it's there.
    # We group by AoA_deg and take the first non-null value for other columns.
    # Note: Filename might be ambiguous if we merge, but we can keep the first one or list them.
    # For simplicity, we'll keep the first filename found for that AoA.
    
    # Grouping logic
    group_cols = []
    if df["Velocity"].notna().any():
        group_cols.append("Velocity")
    if df["AoA_deg"].notna().any():
        group_cols.append("AoA_deg")
        
    if group_cols:
        df = df.groupby(group_cols, as_index=False).first()
    else:
        # Fallback if no grouping keys found (unlikely if parsing worked)
        pass
    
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

