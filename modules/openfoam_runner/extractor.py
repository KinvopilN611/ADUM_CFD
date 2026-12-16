import os


class ZeroForceCoeffsError(RuntimeError):
    """Raised when forceCoeffs reports zero lift and drag for the full recent window."""


def force_coefficients_zero_last_20(cl_values, cd_values, window=20):
    """True only if both coefficient histories have window recorded values at exactly 0.0."""
    if len(cl_values) < window or len(cd_values) < window:
        return False
    cl_tail = cl_values[-window:]
    cd_tail = cd_values[-window:]
    return all(value == 0.0 for value in cl_tail) and all(value == 0.0 for value in cd_tail)


class Extractor:
    def __init__(self, case_dir):
        self.case_dir = case_dir
        
    def get_force_coeffs(self):
        """
        Parses postProcessing/forceCoeffs/0/forceCoeffs.dat
        Returns a dictionary with 'Cd', 'Cl', 'Cm'.
        """
        base_pp = os.path.join(self.case_dir, "postProcessing", "forceCoeffs")
        if not os.path.exists(base_pp):
            print(f"[Extractor] postProcessing not found at {base_pp}")
            return None
            
        # Find time directory (usually '0')
        times = sorted([d for d in os.listdir(base_pp) if os.path.isdir(os.path.join(base_pp, d))])
        if not times:
            print(f"[Extractor] No time directories found in {base_pp}")
            return None
        
        # Use latest start time found (usually just one)
        latest_time_dir = times[-1]
        
        # Try potential filenames
        filenames = ["coefficient.dat", "forceCoeffs.dat"]
        dat_file = None
        for fn in filenames:
            temp_path = os.path.join(base_pp, latest_time_dir, fn)
            if os.path.exists(temp_path):
                dat_file = temp_path
                break
        
        if not dat_file:
            print(f"[Extractor] No data file found in postProcessing. Trying time folders fallback...")
            fallback_res = self.get_force_coeffs_from_time_folders()
            if fallback_res:
                return fallback_res
            return None
            
        try:
            with open(dat_file, "r") as f:
                lines = f.readlines()
                
            # Filter valid data lines
            data_lines = [l.strip() for l in lines if l.strip() and not l.startswith("#")]
            header_lines = [l.strip() for l in lines if l.strip().startswith("#")]
            
            if not data_lines:
                print(f"[Extractor] No data lines found in {dat_file}")
                return None

            # Determine indices from header if possible
            # Standard header: # Time    Cm    Cd    Cl    ...
            # v2012 header: # Time Cd Cs Cl CmRoll CmPitch CmYaw ...
            idx_map = {'Time': 0, 'Cd': 1, 'Cl': 2, 'Cm': 3} # Very basic default
            
            if header_lines:
                # Find the line that actually contains column names
                # Usually it's the one starting with "# Time" or "#Time"
                header_line = ""
                for hl in reversed(header_lines):
                    if "Time" in hl and ("Cd" in hl or "Cl" in hl):
                        header_line = hl
                        break
                
                if header_line:
                    cols = header_line.replace('#', '').strip().split()
                    found_map = {}
                    for i, col in enumerate(cols):
                        # Support various naming conventions
                        if col.lower() == 'time': found_map['Time'] = i
                        elif col.lower() == 'cd': found_map['Cd'] = i
                        elif col.lower() == 'cl': found_map['Cl'] = i
                        elif col.lower() in ['cm', 'cmpitch']: found_map['Cm'] = i
                    
                    if len(found_map) >= 3:
                        idx_map = found_map

            cl_history = []
            cd_history = []
            for line in data_lines:
                p = [part.replace('(', '').replace(')', '') for part in line.split()]
                if len(p) > max(idx_map.values()):
                    try:
                        cl_history.append(float(p[idx_map['Cl']]))
                        cd_history.append(float(p[idx_map['Cd']]))
                    except (KeyError, TypeError, ValueError):
                        continue
            if force_coefficients_zero_last_20(cl_history, cd_history):
                raise ZeroForceCoeffsError(
                    "ForceCoeffs guard failed: Cl and Cd are exactly 0.0 for the last 20 "
                    "recorded iterations"
                )
            
            # Get conversion status
            is_converged = False
            if len(data_lines) > 100:
                last_100 = data_lines[-100:]
                cl_values = []
                cd_values = []
                for l in last_100:
                    p = [parts.replace('(', '').replace(')', '') for parts in l.split()]
                    if len(p) > max(idx_map.values()):
                        cl_values.append(float(p[idx_map['Cl']]))
                        cd_values.append(float(p[idx_map['Cd']]))
                
                if cl_values and cd_values:
                    import statistics
                    cl_std = statistics.stdev(cl_values) if len(cl_values) > 1 else 1.0
                    cd_std = statistics.stdev(cd_values) if len(cd_values) > 1 else 1.0
                    # Check if relative variation is small (e.g. < 0.1% or absolute < 0.0001)
                    avg_cl = sum(cl_values)/len(cl_values)
                    if abs(avg_cl) > 0.1:
                        rel_cl = cl_std / abs(avg_cl)
                    else:
                        rel_cl = cl_std # absolute check for near-zero lift
                    
                    if rel_cl < 0.005 and cd_std < 0.001:
                        is_converged = True

            # Get last line
            last_line = data_lines[-1]
            parts = last_line.split()
            
            # Remove parentheses if present
            parts = [p.replace('(', '').replace(')', '') for p in parts]

            if len(parts) <= max(idx_map.values()):
                print(f"[Extractor] Insufficient columns in last line: {last_line}")
                return None
                
            return {
                "Time": float(parts[idx_map['Time']]),
                "Cm": float(parts[idx_map.get('Cm', 1)]), # Fallback to index 1 if Cm not found
                "Cd": float(parts[idx_map['Cd']]),
                "Cl": float(parts[idx_map['Cl']]),
                "ResultTime": float(parts[idx_map['Time']]),
                "IsConverged": is_converged
            }
            
        except ZeroForceCoeffsError:
            raise
        except Exception as e:
            print(f"[Extractor] Error parsing {dat_file}: {e}")
            return None


    def get_force_coeffs_from_time_folders(self):
        """
        Fallback: Parses <time>/uniform/functionObjects/functionObjectProperties
        """
        # Find all numeric directories
        time_dirs = []
        for d in os.listdir(self.case_dir):
            if os.path.isdir(os.path.join(self.case_dir, d)) and d.replace('.', '', 1).isdigit():
                time_dirs.append(d)
        
        if not time_dirs:
            return None
            
        time_dirs.sort(key=float)
        
        # Check from latest backwards
        for t in reversed(time_dirs):
            fpath = os.path.join(self.case_dir, t, "uniform", "functionObjects", "functionObjectProperties")
            if os.path.exists(fpath):
                try:
                    with open(fpath, "r") as f:
                        content = f.read()
                    
                    # Very crude parsing of OpenFOAM dict
                    res = {"Time": float(t), "ResultTime": float(t)}
                    
                    # Look for scalar blocks
                    import re
                    # Look for Cd, Cl, CmPitch in the results block
                    # Pattern example: Cd              0.02431852131901218;
                    for key, search_key in [("Cd", "Cd"), ("Cl", "Cl"), ("Cm", "CmPitch")]:
                        match = re.search(rf"\b{search_key}\s+([-+]?[\d.eE+-]+);", content)
                        if match:
                            res[key] = float(match.group(1))
                    
                    if "Cd" in res and "Cl" in res:
                        if "Cm" not in res: res["Cm"] = 0.0 # Default if CmPitch not found
                        res["IsConverged"] = False
                        # print(f"[Extractor] Found values in fallback {fpath}: {res}")
                        return res
                except Exception as e:
                    print(f"[Extractor] Error parsing fallback {fpath}: {e}")
                    
        return None


def extract_coefficients(case_dir, latest_time=True):
    """
    Top-level wrapper for Extractor to match the integration signature.
    Returns: {'CL': [val], 'CD': [val], 'Cm': [val]}
    """
    ext = Extractor(case_dir)
    res = ext.get_force_coeffs()
    if res:
        return {
            'CL': [res['Cl']],
            'CD': [res['Cd']],
            'Cm': [res['Cm']],
            'converged': bool(res.get('IsConverged', False))
        }
    # FIXED: return NaN instead of 0.0 so the caller can detect failure.
    # Returning 0.0 silently corrupts the surrogate with physically wrong data.
    import math, os
    pp_dir = os.path.join(case_dir, "postProcessing")
    if os.path.exists(pp_dir):
        contents = []
        for root, dirs, files in os.walk(pp_dir):
            for f in files:
                contents.append(os.path.relpath(os.path.join(root, f), pp_dir))
        print(f"[Extractor] postProcessing exists but parse failed. Contents: {contents}")
    else:
        print(f"[Extractor] postProcessing directory missing entirely at: {pp_dir}")
    return {
        'CL': [math.nan],  # FIXED: was 0.0 — NaN propagates to surrogate penalty logic
        'CD': [math.nan],
        'Cm': [math.nan]
    }
