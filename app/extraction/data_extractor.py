import re
import pandas as pd
from pathlib import Path
import math
import sys
import os

# Try to import stall detection if available in the parent directory or path
try:
 HEAD
    from extraction.stall_detection import detect_stall
except ImportError:
    try:
        from stall_detection import detect_stall
    except ImportError:
        detect_stall = None

    from stall_detection import detect_stall
except ImportError:
    detect_stall = None
 165b3bb337f7b527ffe7eff311f52b5f37ab6252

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
    """Parses a single .frp file to extract AoA, Velocity, CL, and CD."""
    try:
        lines = filepath.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception as e:
        print(f"Error reading {filepath.name}: {e}")
        return {}

    result = {
        "Filename": filepath.name,
        "AoA_deg": None,
        "AoA_reported": None,
        "CL": None,
        "CD": None,
        "Velocity": None
    }

    # Velocity from filename (vs_ pattern)
    vel_match = re.search(r"vs[_=]*(-?\d+\.?\d*)", filepath.stem, re.IGNORECASE)
    if vel_match:
        result["Velocity"] = float(vel_match.group(1))

    # AoA from filename
    aoa_match = re.search(r"aoa[_=]*(-?\d+\.?\d*)", filepath.stem, re.IGNORECASE)
    if aoa_match:
        result["AoA_deg"] = float(aoa_match.group(1))
    else:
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

    # Extract values
    pressC, totC = extract_values(lines, "Forces - Direction Vector", "Net")
    if totC is None:
        pressC, totC = extract_values(lines, '"Force Report"', "Net")

    if totC is not None:
        if filepath.name.lower().startswith("cl_"):
            result["CL"] = totC
        elif filepath.name.lower().startswith("cd_"):
            result["CD"] = totC

    # Fallback: If AoA_deg (from filename) is missing, use AoA_reported
    if result["AoA_deg"] is None and result["AoA_reported"] is not None:
        result["AoA_deg"] = result["AoA_reported"]

    return result

def process_folder(folder_path):
    """Scans a folder for .frp files and returns a DataFrame."""
    folder = Path(folder_path)
    if not folder.exists():
        return None

    files = sorted(folder.glob("*.frp"))
    results = []

    for file in files:
        parsed = parse_force_report(file)
        # Filter out incomplete parses
        if (parsed.get("AoA_deg") is not None or parsed.get("Velocity") is not None) and \
           (parsed.get("CL") is not None or parsed.get("CD") is not None):
            results.append(parsed)

    if not results:
        return None

    df = pd.DataFrame(results)
    
    # Grouping logic
    group_cols = []
    if "Velocity" in df.columns and df["Velocity"].notna().any():
        group_cols.append("Velocity")
    if "AoA_deg" in df.columns and df["AoA_deg"].notna().any():
        group_cols.append("AoA_deg")
        
    if group_cols:
        df = df.groupby(group_cols, as_index=False).first()
        
    return df

def run_stall_detection(df):
    """Runs stall detection on the DataFrame if available."""
    if detect_stall is None:
        return None, "Stall detection module not found."
        
    if "AoA_deg" not in df.columns or "CL" not in df.columns:
        return None, "Data missing AoA or CL columns."

    try:
        df_sorted = df.sort_values("AoA_deg")
        stall_angle = detect_stall(df_sorted["AoA_deg"].values, df_sorted["CL"].values)
        return stall_angle, None
    except Exception as e:
        return None, str(e)
