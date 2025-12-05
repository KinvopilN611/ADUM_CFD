import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox, font, Toplevel
import threading
import sys
import math
import subprocess
import time
import re
import pandas as pd
import numpy as np
from pathlib import Path
import datetime
import os

# Matplotlib integration
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

# Import stall detection
try:
    from stall_detection import detect_stall
except ImportError:
    detect_stall = None

# Import Polar Analysis and Defaults
try:
    from fluent_auto.fluent_auto_data import fit_lift_curve, fit_drag_polar, quadratic, DEFAULT_CHORD, DEFAULT_AREA, DEFAULT_AR
except ImportError:
    fit_lift_curve = None
    fit_drag_polar = None
    quadratic = None
    DEFAULT_CHORD = 0.4
    DEFAULT_AREA = 0.3878871
    DEFAULT_AR = DEFAULT_AREA / (DEFAULT_CHORD ** 2)

# ========================== LOGIC CLASS ==========================

class FluentAutomationLogic:
    def __init__(self, config, log_callback):
        self.config = config
        self.log = log_callback
        self.stop_event = threading.Event()

    def clean_case_name(self, case_path: Path) -> str:
        raw = case_path.name
        return re.sub(r"(\.cas(\.h5)?|\.h5)$", "", raw, flags=re.IGNORECASE)

    def generate_multi_aoa_journal(self, case_path):
        case_path = Path(case_path)
        case_name = self.clean_case_name(case_path)
        journal_dir = Path(self.config["journal_dir"])
        journal_dir.mkdir(parents=True, exist_ok=True)
        
        journal_path = journal_dir / f"{case_name}_aoa_sweep.jou"

        min_aoa = self.config["min_aoa"]
        max_aoa = self.config["max_aoa"]
        n_angles = self.config["n_angles"]
        velocity = self.config["velocity"]
        iterations = self.config["iterations"]
        
        # Use configured values for reference geometry, fallback to defaults
        ref_area = self.config.get("area", DEFAULT_AREA)
        ref_chord = self.config.get("chord", DEFAULT_CHORD)

        output_dir = Path(self.config["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        if n_angles > 1:
            step = (max_aoa - min_aoa) / (n_angles - 1)
            aoa_values = [min_aoa + i * step for i in range(n_angles)]
        else:
            aoa_values = [min_aoa]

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
            vx = velocity * math.cos(rad)
            vz = velocity * math.sin(rad)
            report_cos = math.cos(rad)
            report_sin = math.sin(rad)

            label = f"aoa_{int(round(aoa))}".replace("+", "")

            cd_file = output_dir / f"cd_{case_name}_{label}.frp"
            cl_file = output_dir / f"cl_{case_name}_{label}.frp"
            yplus_file = output_dir / f"yplus_{case_name}_{label}.frp"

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
                ]

            # Common commands for all AoA
            lines += [
                f'(ti-menu-load-string "solve/report-definitions/edit cd force-vector {report_cos:.3f} 0 {report_sin:.3f}")',
                f'(ti-menu-load-string "solve/report-definitions/edit cl force-vector {-report_sin:.3f} 0 {report_cos:.3f}")',
                f'(ti-menu-load-string "report/reference-values density 1.225")',
                f'(ti-menu-load-string "report/reference-values velocity 20.0")',
                f'(ti-menu-load-string "report/reference-values area  {ref_area}")',
                f'(ti-menu-load-string "report/reference-values length {ref_chord}")',
                f'(ti-menu-load-string "solve/initialize hyb-initialization")',
                f'(ti-menu-load-string "solve/iterate {iterations}")',
                f'(ti-menu-load-string "report/forces/wall-forces yes {report_cos:.3f} 0 {report_sin:.3f} yes {cd_file.as_posix()}")',
                f'(ti-menu-load-string "report/forces/wall-forces yes {-report_sin:.3f} 0 {report_cos:.3f} yes {cl_file.as_posix()}")',
                f'(ti-menu-load-string "report/surface-integrals area-weighted-avg fluid:1 wing y-plus yes {yplus_file.as_posix()}")',
                ""
            ]

        lines.append(f'(ti-menu-load-string "file/write-data {(case_path.parent / case_name).as_posix()}")')
        lines.append("(exit)")

        journal_path.write_text("\n".join(lines))
        self.log(f"Created journal: {journal_path.name}")
        return journal_path

    def run_fluent(self, journal_file):
        self.log(f"\nRunning {journal_file.name} ...")
        start_time = time.time()

        cmd = [
            self.config["fluent_path"],
            "3ddp",
            f"-t{self.config['n_cores']}",
            "-double",
            "-wait",
            "-i",
            str(journal_file)
        ]

        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

        proc = subprocess.Popen(
            cmd, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT, 
            text=True,
            startupinfo=startupinfo
        )

        log_path = journal_file.with_suffix(".log")
        with open(log_path, "w", encoding="utf-8") as log_file:
            for line in proc.stdout:
                if self.stop_event.is_set():
                    proc.terminate()
                    self.log("Process stopped by user.")
                    break
                timestamp = datetime.datetime.now().strftime("%H:%M:%S")
                log_line = f"[{timestamp}] {line}"
                log_file.write(log_line)
        
        proc.wait()
        elapsed = time.time() - start_time
        self.log(f"Finished: {journal_file.name} in {elapsed/60:.2f} minutes")

    def safe_float(self, token: str) -> float:
        return float(token.strip("()"))

    def extract_values(self, lines, table_marker, row_name="Net"):
        capture = False
        for line in lines:
            if table_marker in line:
                capture = True
                continue
            if capture and line.strip().startswith(row_name):
                parts = line.split()
                if len(parts) >= 7:
                    try:
                        pressC = self.safe_float(parts[4])
                        totC = self.safe_float(parts[6])
                        return pressC, totC
                    except ValueError:
                        return None, None
        return None, None

    def parse_force_report(self, filepath):
        try:
            lines = filepath.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception as e:
            self.log(f"Error reading {filepath.name}: {e}")
            return {}

        result = {
            "Filename": filepath.name,
            "AoA_deg": None,
            "AoA_reported": None,
            "CL": None,
            "CD": None,
        }

        aoa_match = re.search(r"aoa[_=]*(-?\d+\.?\d*)", filepath.stem, re.IGNORECASE)
        if aoa_match:
            result["AoA_deg"] = float(aoa_match.group(1))
        else:
            prefix_match = re.search(r"(?:cl|cd)[_=]*(-?\d+\.?\d*)", filepath.stem, re.IGNORECASE)
            if prefix_match:
                result["AoA_deg"] = float(prefix_match.group(1))

        for line in lines:
            if line.strip().startswith("Forces - Direction Vector"):
                vec_match = re.search(r"\(([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\)", line)
                if vec_match:
                    x = float(vec_match.group(1))
                    z = float(vec_match.group(3))
                    angle = math.degrees(math.atan2(z, x))
                    result["AoA_reported"] = angle
                break

        pressC, totC = self.extract_values(lines, "Forces - Direction Vector", "Net")
        if totC is None:
            pressC, totC = self.extract_values(lines, '"Force Report"', "Net")

        if totC is not None:
            if filepath.name.lower().startswith("cl_"):
                result["CL"] = totC
            elif filepath.name.lower().startswith("cd_"):
                result["CD"] = totC

        return result

    def extract_all_frp(self):
        folder = Path(self.config["output_dir"])
        self.log(f"Looking for .frp files in {folder}...")
        files = sorted(folder.glob("*.frp"))
        self.log(f"Found {len(files)} .frp files.")
        
        results = []
        for file in files:
            parsed = self.parse_force_report(file)
            if parsed.get("AoA_deg") is not None and (parsed.get("CL") is not None or parsed.get("CD") is not None):
                results.append(parsed)
            else:
                pass 

        if not results:
            self.log("No valid results extracted.")
            return None

        df = pd.DataFrame(results)
        df = df.groupby("AoA_deg", as_index=False).first()
        
        # --- STALL DETECTION ---
        if detect_stall:
            try:
                self.log("\nRunning Stall Detection...")
                # Ensure we have enough points and sorted by AoA
                df_sorted = df.sort_values("AoA_deg")
                stall_angle = detect_stall(df_sorted["AoA_deg"].values, df_sorted["CL"].values)
                
                if stall_angle is not None:
                    self.log(f"!!! DETECTED STALL ANGLE: {stall_angle:.2f} deg !!!")
                    messagebox.showinfo("Stall Detected", f"Stall detected at {stall_angle:.2f} degrees!")
                else:
                    self.log("Stall not detected in the current range.")
            except Exception as e:
                self.log(f"Stall detection failed: {e}")
        else:
            self.log("\nStall detection module not found.")

        return df

    def run_process(self):
        try:
            cases_dir = Path(self.config["cases_dir"])
            case_files = sorted(cases_dir.glob("*.cas*"))
            
            if not case_files:
                self.log("No case files found in selected directory.")
                return

            self.log(f"Found {len(case_files)} case files.")

            for case_file in case_files:
                if self.stop_event.is_set():
                    break
                journal = self.generate_multi_aoa_journal(case_file)
                self.run_fluent(journal)

            if not self.stop_event.is_set():
                self.log("\nExtracting results...")
                df = self.extract_all_frp()

                if df is not None:
                    out = Path(self.config["output_dir"]) / "all_forces_summary.csv"
                    df.to_csv(out, index=False)
                    self.log(f"Saved summary to: {out}")
                
                self.log("\nAll tasks completed successfully!")
            else:
                self.log("\nTask stopped by user.")

        except Exception as e:
            self.log(f"\nCRITICAL ERROR: {e}")
            import traceback
            self.log(traceback.format_exc())

# ========================== PLOT CLASS ==========================

class PlotDashboard:
    def __init__(self, parent, output_dir, logic_instance):
        self.window = Toplevel(parent)
        self.window.title("Live Simulation Results")
        self.window.geometry("1100x700")
        self.output_dir = Path(output_dir)
        self.logic = logic_instance
        self.running = True

        # Main Layout: Left (Plots), Right (Stats)
        main_frame = ttk.Frame(self.window)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Plot Frame
        plot_frame = ttk.Frame(main_frame)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Stats Frame
        stats_frame = ttk.Frame(main_frame, padding=10)
        stats_frame.pack(side=tk.RIGHT, fill=tk.Y, expand=False)
        
        ttk.Label(stats_frame, text="Analysis Results", font=("Segoe UI", 12, "bold")).pack(pady=(0, 10))
        self.stats_text = tk.Text(stats_frame, width=30, height=40, font=("Consolas", 9), state='disabled', bg="#f0f0f0")
        self.stats_text.pack(fill=tk.BOTH, expand=True)

        # Matplotlib Figure
        self.fig = Figure(figsize=(8, 5), dpi=100)
        self.ax1 = self.fig.add_subplot(221) # CL vs AoA
        self.ax2 = self.fig.add_subplot(222) # CD vs CL
        self.ax3 = self.fig.add_subplot(223) # CD vs AoA
        self.ax4 = self.fig.add_subplot(224) # Efficiency

        self.fig.tight_layout(pad=3.0)

        # Canvas
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Toolbar
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Start update loop
        self.update_plots()
        self.window.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_close(self):
        self.running = False
        self.window.destroy()

    def update_stats(self, text):
        self.stats_text.configure(state='normal')
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(tk.END, text)
        self.stats_text.configure(state='disabled')

    def update_plots(self):
        if not self.running:
            return

        try:
            # Re-use extraction logic to get current data
            # We suppress logs here to avoid spamming the main window
            files = sorted(self.output_dir.glob("*.frp"))
            results = []
            for file in files:
                parsed = self.logic.parse_force_report(file)
                if parsed.get("AoA_deg") is not None and (parsed.get("CL") is not None or parsed.get("CD") is not None):
                    results.append(parsed)
            
            if results:
                df = pd.DataFrame(results)
                df = df.groupby("AoA_deg", as_index=False).first().sort_values("AoA_deg")

                # Clear axes
                self.ax1.clear()
                self.ax2.clear()
                self.ax3.clear()
                self.ax4.clear()

                # --- ANALYSIS ---
                stats_str = "--- Simulation Stats ---\n\n"
                
                # 1. Lift Curve (CL vs AoA)
                self.ax1.plot(df["AoA_deg"], df["CL"], 'b-o', label="Data")
                self.ax1.set_title("Lift Curve ($C_L$ vs AoA)")
                self.ax1.set_xlabel("AoA (deg)")
                self.ax1.set_ylabel("$C_L$")
                self.ax1.grid(True)

                # Fit Lift Curve
                if fit_lift_curve and len(df) > 3:
                    try:
                        slope, slope_rad, alpha0, _, _ = fit_lift_curve(df["AoA_deg"].values, df["CL"].values)
                        stats_str += f"Lift Slope: {slope:.4f} /deg\n"
                        stats_str += f"Alpha0: {alpha0:.2f} deg\n"
                        
                        # Plot linear fit
                        aoa_range = np.linspace(df["AoA_deg"].min(), df["AoA_deg"].max(), 100)
                        cl_fit = slope * aoa_range + (-slope * alpha0)
                        self.ax1.plot(aoa_range, cl_fit, 'b--', alpha=0.5, label=f"Fit (a={slope:.3f})")
                    except Exception as e:
                        stats_str += f"Lift Fit Error: {e}\n"

                # Stall Detection
                if detect_stall and len(df) > 3:
                    stall_angle = detect_stall(df["AoA_deg"].values, df["CL"].values)
                    if stall_angle is not None:
                        self.ax1.axvline(x=stall_angle, color='r', linestyle='--', label=f"Stall: {stall_angle:.1f}°")
                        stats_str += f"Stall Angle: {stall_angle:.1f} deg\n"
                        
                        # Get CL max
                        cl_max = df[df["AoA_deg"] == stall_angle]["CL"].values[0] if not df[df["AoA_deg"] == stall_angle].empty else df["CL"].max()
                        stats_str += f"CL Max: {cl_max:.4f}\n"

                self.ax1.legend()

                # 2. Drag Polar (CD vs CL)
                if "CD" in df.columns:
                    self.ax2.plot(df["CD"], df["CL"], 'g-o', label="Data")
                    self.ax2.set_title("Drag Polar ($C_L$ vs $C_D$)")
                    self.ax2.set_xlabel("$C_D$")
                    self.ax2.set_ylabel("$C_L$")
                    self.ax2.grid(True)

                    # Fit Drag Polar
                    if fit_drag_polar and len(df) > 3:
                        try:
                            CD0, k, _ = fit_drag_polar(df["CL"].values, df["CD"].values)
                            stats_str += f"\nCD0: {CD0:.5f}\n"
                            stats_str += f"k (Induced): {k:.4f}\n"
                            
                            # Calculate Oswald e
                            # Priority: Config AR -> Config Area/Chord -> Default AR
                            AR = None
                            config_ar = self.logic.config.get("ar")
                            config_area = self.logic.config.get("area")
                            config_chord = self.logic.config.get("chord")

                            if config_ar:
                                AR = config_ar
                            elif config_area and config_chord:
                                AR = config_area / (config_chord ** 2)
                            else:
                                AR = DEFAULT_AR

                            if k > 0 and AR:
                                e = 1.0 / (math.pi * AR * k)
                                stats_str += f"Oswald e: {e:.3f}\n(AR={AR:.2f})\n"

                            # Plot quadratic fit
                            cl_range = np.linspace(df["CL"].min(), df["CL"].max(), 100)
                            cd_fit = quadratic(cl_range, CD0, k)
                            self.ax2.plot(cd_fit, cl_range, 'g--', alpha=0.5, label="Quad Fit")
                        except Exception as e:
                            stats_str += f"Drag Fit Error: {e}\n"
                    
                    self.ax2.legend()

                # 3. Drag Curve (CD vs AoA)
                if "CD" in df.columns:
                    self.ax3.plot(df["AoA_deg"], df["CD"], 'r-o')
                    self.ax3.set_title("Drag Curve ($C_D$ vs AoA)")
                    self.ax3.set_xlabel("AoA (deg)")
                    self.ax3.set_ylabel("$C_D$")
                    self.ax3.grid(True)

                # 4. Efficiency (CL/CD vs AoA)
                if "CD" in df.columns and "CL" in df.columns:
                    # Avoid division by zero
                    df["Eff"] = df.apply(lambda row: row["CL"]/row["CD"] if row["CD"] != 0 else 0, axis=1)
                    self.ax4.plot(df["AoA_deg"], df["Eff"], 'm-o')
                    self.ax4.set_title("Efficiency ($C_L/C_D$ vs AoA)")
                    self.ax4.set_xlabel("AoA (deg)")
                    self.ax4.set_ylabel("$L/D$")
                    self.ax4.grid(True)
                    
                    max_eff = df["Eff"].max()
                    stats_str += f"\nMax L/D: {max_eff:.2f}"

                self.update_stats(stats_str)
                self.canvas.draw()

        except Exception as e:
            print(f"Plot update error: {e}")

        # Schedule next update (5 seconds)
        self.window.after(5000, self.update_plots)

# ========================== UI CLASS ==========================

class FluentApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fluent Automation Controller")
        self.root.geometry("1200x700")
        
        # --- THEME CONFIGURATION ---
        self.colors = {
            "bg": "#bfbfbf",
            "fg": "#000000",
            "accent": "#ffcc99",
            "accent_hover": "#ffbb88",
            "panel": "#d0d0d0",
            "entry_bg": "#ffffff",
            "entry_fg": "#000000",
            "text_bg": "#ffffff",
            "success": "#4caf50",
            "error": "#f44336",
            "border": "#444444"
        }
        
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Configure styles
        self.style.configure(".", background=self.colors["bg"], foreground=self.colors["fg"], font=("Segoe UI", 9))
        self.style.configure("TFrame", background=self.colors["bg"])
        self.style.configure("Panel.TFrame", background=self.colors["panel"], relief="flat")
        
        self.style.configure("TLabel", background=self.colors["bg"], foreground=self.colors["fg"])
        self.style.configure("Panel.TLabel", background=self.colors["panel"], foreground=self.colors["fg"])
        self.style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"), foreground="#333333")
        
        self.style.configure("TLabelframe", background=self.colors["bg"], bordercolor=self.colors["border"], borderwidth=2, relief="solid")
        self.style.configure("TLabelframe.Label", background=self.colors["bg"], foreground="#333333", font=("Segoe UI", 9, "bold"))

        self.style.configure("TEntry", 
                             fieldbackground=self.colors["entry_bg"], 
                             foreground=self.colors["entry_fg"], 
                             bordercolor=self.colors["border"], 
                             lightcolor=self.colors["border"], 
                             darkcolor=self.colors["border"],
                             borderwidth=2,
                             relief="solid")
        
        self.style.configure("TButton", background=self.colors["accent"], foreground="black", borderwidth=1, bordercolor=self.colors["border"], focuscolor=self.colors["accent"], font=("Segoe UI", 9, "bold"), padding=4)
        self.style.map("TButton", background=[("active", self.colors["accent_hover"]), ("disabled", "#999999")])
        
        self.style.configure("Stop.TButton", background=self.colors["error"], foreground="white")
        self.style.map("Stop.TButton", background=[("active", "#d32f2f"), ("disabled", "#999999")])

        self.root.configure(bg=self.colors["bg"])

        self.start_time = None
        self.is_running = False
        self.logic = None # Initialize logic placeholder

        self.setup_ui()
        
        # Default values
        self.defaults = {
            "fluent_path": r"D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\fluent.exe",
            "cases_dir": r"D:\ADUM\Aoa\23_11_2025",
            "output_dir": r"D:\ADUM\Aoa\23_11_2025\data",
            "journal_dir": r"D:\ADUM\Aoa\23_11_2025\journal",
            "min_aoa": "-5",
            "max_aoa": "25",
            "n_angles": "31",
            "velocity": "20.0",
            "iterations": "150",
            "n_cores": "4",
            "chord": str(DEFAULT_CHORD),
            "area": str(DEFAULT_AREA),
            "ar": ""
        }
        self.load_defaults()

    def setup_ui(self):
        # Main container
        main_container = ttk.Frame(self.root, padding="10")
        main_container.pack(fill=tk.BOTH, expand=True)

        # Header
        header_frame = ttk.Frame(main_container)
        header_frame.pack(fill=tk.X, side=tk.TOP, pady=(0, 10))
        ttk.Label(header_frame, text="Fluent Automation Controller", style="Header.TLabel").pack(side=tk.LEFT)
        self.time_label = ttk.Label(header_frame, text="Run Time: 00:00:00", font=("Consolas", 14, "bold"))
        self.time_label.pack(side=tk.RIGHT)

        # --- BOTTOM BAR (Controls) ---
        bottom_bar = ttk.Frame(main_container)
        bottom_bar.pack(fill=tk.X, side=tk.BOTTOM, pady=(10, 0))

        self.start_btn = ttk.Button(bottom_bar, text="START PROCESSING", command=self.start_process, cursor="hand2")
        self.start_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10), ipady=5)

        self.stop_btn = ttk.Button(bottom_bar, text="STOP", command=self.stop_process, style="Stop.TButton", state=tk.DISABLED, cursor="hand2")
        self.stop_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0), ipady=5)

        # PLOT BUTTON
        self.plot_btn = ttk.Button(bottom_bar, text="Show Live Plots", command=self.show_plots, cursor="hand2")
        self.plot_btn.pack(side=tk.RIGHT, fill=tk.X, padx=(10, 0), ipady=5)

        # Content Split (Left: Settings, Right: Logs)
        content_frame = ttk.Frame(main_container)
        content_frame.pack(fill=tk.BOTH, expand=True)

        # --- LEFT COLUMN (Settings) ---
        left_col = ttk.Frame(content_frame)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 15))
        
        # Paths
        paths_frame = ttk.LabelFrame(left_col, text="  Configuration Paths  ", padding="10")
        paths_frame.pack(fill=tk.X, pady=(0, 10))

        self.path_vars = {}
        paths = [
            ("Fluent Executable", "fluent_path", True),
            ("Cases Directory", "cases_dir", False),
            ("Output Directory", "output_dir", False),
            ("Journal Directory", "journal_dir", False)
        ]

        for i, (label, key, is_file) in enumerate(paths):
            ttk.Label(paths_frame, text=label).pack(anchor="w", pady=(5, 2))
            
            row_frame = ttk.Frame(paths_frame)
            row_frame.pack(fill=tk.X, pady=(0, 10))
            
            var = tk.StringVar()
            self.path_vars[key] = var
            entry = ttk.Entry(row_frame, textvariable=var, font=("Segoe UI", 10))
            entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10), ipady=2)
            
            btn = ttk.Button(row_frame, text="Browse", width=8,
                             command=lambda k=key, f=is_file: self.browse(k, f))
            btn.pack(side=tk.LEFT)

        # Parameters
        params_frame = ttk.LabelFrame(left_col, text="  Simulation Parameters  ", padding="10")
        params_frame.pack(fill=tk.X, pady=(0, 10))

        self.param_vars = {}
        params = [
            ("Min AoA", "min_aoa"), ("Max AoA", "max_aoa"), ("N Angles", "n_angles"),
            ("Velocity (m/s)", "velocity"), ("Iterations", "iterations"), ("N Cores", "n_cores"),
            ("Chord (m)", "chord"), ("Area (m^2)", "area"), ("Aspect Ratio", "ar")
        ]

        for i, (label, key) in enumerate(params):
            row = i // 2
            col = i % 2
            
            p_frame = ttk.Frame(params_frame)
            p_frame.grid(row=row, column=col, sticky="ew", padx=10, pady=10)
            
            ttk.Label(p_frame, text=label).pack(anchor="w")
            var = tk.StringVar()
            self.param_vars[key] = var
            ttk.Entry(p_frame, textvariable=var, width=12, font=("Segoe UI", 10)).pack(fill=tk.X, pady=(2, 0), ipady=2)

        params_frame.columnconfigure(0, weight=1)
        params_frame.columnconfigure(1, weight=1)

        # --- RIGHT COLUMN (Logs) ---
        right_col = ttk.Frame(content_frame)
        right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Log Area
        log_frame = ttk.LabelFrame(right_col, text="  Execution Log  ", padding="10")
        log_frame.pack(fill=tk.BOTH, expand=True)

        self.log_area = scrolledtext.ScrolledText(
            log_frame, 
            state='disabled', 
            bg=self.colors["text_bg"], 
            fg=self.colors["fg"],
            insertbackground="black",
            font=("Consolas", 9),
            relief="solid",
            borderwidth=2,
            padx=10,
            pady=10
        )
        self.log_area.pack(fill=tk.BOTH, expand=True)

    def load_defaults(self):
        for key, val in self.defaults.items():
            if key in self.path_vars:
                self.path_vars[key].set(val)
            elif key in self.param_vars:
                self.param_vars[key].set(val)

    def browse(self, key, is_file):
        if is_file:
            path = filedialog.askopenfilename(filetypes=[("Executables", "*.exe"), ("All Files", "*.*")])
        else:
            path = filedialog.askdirectory()
        
        if path:
            path = path.replace("/", "\\")
            self.path_vars[key].set(path)

    def log(self, message):
        self.root.after(0, self._append_log, message)

    def _append_log(self, message):
        self.log_area.configure(state='normal')
        self.log_area.insert(tk.END, message + "\n")
        self.log_area.see(tk.END)
        self.log_area.configure(state='disabled')

    def update_timer(self):
        if self.is_running and self.start_time:
            elapsed = int(time.time() - self.start_time)
            formatted = str(datetime.timedelta(seconds=elapsed))
            self.time_label.config(text=f"Run Time: {formatted}")
            self.root.after(1000, self.update_timer)

    def get_config(self):
        try:
            config = {
                "fluent_path": self.path_vars["fluent_path"].get(),
                "cases_dir": self.path_vars["cases_dir"].get(),
                "output_dir": self.path_vars["output_dir"].get(),
                "journal_dir": self.path_vars["journal_dir"].get(),
                "min_aoa": float(self.param_vars["min_aoa"].get()),
                "max_aoa": float(self.param_vars["max_aoa"].get()),
                "n_angles": int(self.param_vars["n_angles"].get()),
                "velocity": float(self.param_vars["velocity"].get()),
                "iterations": int(self.param_vars["iterations"].get()),
                "n_cores": int(self.param_vars["n_cores"].get()),
                "chord": float(self.param_vars["chord"].get()),
                "area": float(self.param_vars["area"].get()),
                "ar": float(self.param_vars["ar"].get()) if self.param_vars["ar"].get() else None,
            }
            return config
        except ValueError as e:
            messagebox.showerror("Input Error", f"Invalid number format: {e}")
            return None

    def start_process(self):
        config = self.get_config()
        if not config:
            return

        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.log_area.configure(state='normal')
        self.log_area.delete(1.0, tk.END)
        self.log_area.configure(state='disabled')
        
        self.start_time = time.time()
        self.is_running = True
        self.update_timer()
        
        self.logic = FluentAutomationLogic(config, self.log)
        
        self.thread = threading.Thread(target=self._run_thread)
        self.thread.daemon = True
        self.thread.start()

    def _run_thread(self):
        self.logic.run_process()
        self.root.after(0, self._process_finished)

    def _process_finished(self):
        self.is_running = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        messagebox.showinfo("Done", "Processing finished!")

    def stop_process(self):
        if hasattr(self, 'logic'):
            self.logic.stop_event.set()
            self.log("Stopping... please wait for current step to finish.")
            self.stop_btn.config(state=tk.DISABLED)

    def show_plots(self):
        config = self.get_config()
        if not config:
            messagebox.showwarning("Config Error", "Please check configuration paths first.")
            return

        # Ensure we have a logic instance to use for parsing
        if not hasattr(self, 'logic') or self.logic is None:
             self.logic = FluentAutomationLogic(config, self.log)

        PlotDashboard(self.root, config["output_dir"], self.logic)

if __name__ == "__main__":
    root = tk.Tk()
    try:
        # root.iconbitmap("icon.ico") 
        pass
    except:
        pass
        
    app = FluentApp(root)
    root.mainloop()