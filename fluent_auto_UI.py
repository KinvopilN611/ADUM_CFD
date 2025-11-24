import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox, font
import threading
import sys
import math
import subprocess
import time
import re
import pandas as pd
from pathlib import Path
import datetime
import os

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
                f'(ti-menu-load-string "report/reference-values area  0.3877491")',
                f'(ti-menu-load-string "report/reference-values length 0.4")',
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

# ========================== UI CLASS ==========================

class FluentApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fluent Automation Controller")
        self.root.geometry("900x800")
        
        # --- THEME CONFIGURATION ---
        self.colors = {
            "bg": "#b0b0b0",
            "fg": "#ffffff",
            "accent": "#ffcc99",
            "accent_hover": "#ffbb99",
            "panel": "#3c3c3c",
            "entry_bg": "#4a4a4a",
            "entry_fg": "#ffffff",
            "text_bg": "#1e1e1e",
            "success": "#4caf50",
            "error": "#f44336"
        }
        
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Configure styles
        self.style.configure(".", background=self.colors["bg"], foreground=self.colors["fg"], font=("Segoe UI", 10))
        self.style.configure("TFrame", background=self.colors["bg"])
        self.style.configure("Panel.TFrame", background=self.colors["panel"], relief="flat")
        
        self.style.configure("TLabel", background=self.colors["bg"], foreground=self.colors["fg"])
        self.style.configure("Panel.TLabel", background=self.colors["panel"], foreground=self.colors["fg"])
        self.style.configure("Header.TLabel", font=("Segoe UI", 18, "bold"), foreground=self.colors["accent"])
        
        self.style.configure("TLabelframe", background=self.colors["bg"], bordercolor=self.colors["panel"])
        self.style.configure("TLabelframe.Label", background=self.colors["bg"], foreground=self.colors["accent"], font=("Segoe UI", 11, "bold"))

        self.style.configure("TEntry", fieldbackground=self.colors["entry_bg"], foreground=self.colors["entry_fg"], bordercolor=self.colors["panel"], lightcolor=self.colors["panel"], darkcolor=self.colors["panel"])
        
        self.style.configure("TButton", background=self.colors["accent"], foreground="white", borderwidth=0, focuscolor=self.colors["accent"], font=("Segoe UI", 10, "bold"), padding=8)
        self.style.map("TButton", background=[("active", self.colors["accent_hover"]), ("disabled", "#555555")])
        
        self.style.configure("Stop.TButton", background=self.colors["error"])
        self.style.map("Stop.TButton", background=[("active", "#d32f2f"), ("disabled", "#555555")])

        self.root.configure(bg=self.colors["bg"])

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
            "n_cores": "4"
        }
        self.load_defaults()

    def setup_ui(self):
        # Main container with padding
        main_container = ttk.Frame(self.root, padding="20")
        main_container.pack(fill=tk.BOTH, expand=True)

        # Header
        header_frame = ttk.Frame(main_container)
        header_frame.pack(fill=tk.X, pady=(0, 20))
        ttk.Label(header_frame, text="Fluent Automation Controller", style="Header.TLabel").pack(side=tk.LEFT)
        ttk.Label(header_frame, text="v1.0", foreground="#888888").pack(side=tk.LEFT, padx=10, pady=(8, 0))

        # --- PATHS SECTION ---
        paths_frame = ttk.LabelFrame(main_container, text="  Configuration Paths  ", padding="15")
        paths_frame.pack(fill=tk.X, pady=(0, 15))

        self.path_vars = {}
        paths = [
            ("Fluent Executable", "fluent_path", True),
            ("Cases Directory", "cases_dir", False),
            ("Output Directory", "output_dir", False),
            ("Journal Directory", "journal_dir", False)
        ]

        for i, (label, key, is_file) in enumerate(paths):
            ttk.Label(paths_frame, text=label).grid(row=i, column=0, sticky="w", pady=5)
            var = tk.StringVar()
            self.path_vars[key] = var
            entry = ttk.Entry(paths_frame, textvariable=var)
            entry.grid(row=i, column=1, sticky="ew", padx=10, pady=5)
            
            btn = ttk.Button(paths_frame, text="Browse", width=8,
                             command=lambda k=key, f=is_file: self.browse(k, f))
            btn.grid(row=i, column=2, pady=5)
        
        paths_frame.columnconfigure(1, weight=1)

        # --- PARAMETERS SECTION ---
        params_frame = ttk.LabelFrame(main_container, text="  Simulation Parameters  ", padding="15")
        params_frame.pack(fill=tk.X, pady=(0, 15))

        self.param_vars = {}
        params = [
            ("Min AoA", "min_aoa"), ("Max AoA", "max_aoa"), ("N Angles", "n_angles"),
            ("Velocity (m/s)", "velocity"), ("Iterations", "iterations"), ("N Cores", "n_cores")
        ]

        for i, (label, key) in enumerate(params):
            row = i // 3
            col = (i % 3) * 2
            ttk.Label(params_frame, text=label).grid(row=row, column=col, sticky="w", padx=(0, 5), pady=8)
            var = tk.StringVar()
            self.param_vars[key] = var
            entry = ttk.Entry(params_frame, textvariable=var, width=12)
            entry.grid(row=row, column=col+1, sticky="w", padx=(0, 20), pady=8)

        # --- CONTROLS ---
        controls_frame = ttk.Frame(main_container)
        controls_frame.pack(fill=tk.X, pady=(0, 15))

        self.start_btn = ttk.Button(controls_frame, text="START PROCESSING", command=self.start_process, cursor="hand2")
        self.start_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))

        self.stop_btn = ttk.Button(controls_frame, text="STOP", command=self.stop_process, style="Stop.TButton", state=tk.DISABLED, cursor="hand2")
        self.stop_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))

        # --- LOGGING ---
        log_frame = ttk.LabelFrame(main_container, text="  Execution Log  ", padding="10")
        log_frame.pack(fill=tk.BOTH, expand=True)

        self.log_area = scrolledtext.ScrolledText(
            log_frame, 
            height=10, 
            state='disabled', 
            bg=self.colors["text_bg"], 
            fg=self.colors["fg"],
            insertbackground="white",
            font=("Consolas", 9),
            relief="flat",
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
        
        self.logic = FluentAutomationLogic(config, self.log)
        
        self.thread = threading.Thread(target=self._run_thread)
        self.thread.daemon = True
        self.thread.start()

    def _run_thread(self):
        self.logic.run_process()
        self.root.after(0, self._process_finished)

    def _process_finished(self):
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        messagebox.showinfo("Done", "Processing finished!")

    def stop_process(self):
        if hasattr(self, 'logic'):
            self.logic.stop_event.set()
            self.log("Stopping... please wait for current step to finish.")
            self.stop_btn.config(state=tk.DISABLED)

if __name__ == "__main__":
    root = tk.Tk()
    try:
        # root.iconbitmap("icon.ico") 
        pass
    except:
        pass
        
    app = FluentApp(root)
    root.mainloop()