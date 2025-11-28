import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import sys
import os

# Add current directory to path to allow imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from fluent_auto.fluent_auto_data import load_data
except ImportError:
    # Fallback if running from a different location or if import fails
    def load_data(path: Path):
        df = pd.read_csv(path)
        # Simple column mapping fallback
        cols = {c.lower(): c for c in df.columns}
        aoa_col = next((c for k, c in cols.items() if "aoa" in k), None)
        cl_col = next((c for k, c in cols.items() if "cl" in k), None)
        cd_col = next((c for k, c in cols.items() if "cd" in k), None)
        
        if not all([aoa_col, cl_col, cd_col]):
             raise ValueError("Could not find AoA, CL, CD columns")
             
        return pd.DataFrame({
            "AoA_deg": df[aoa_col],
            "CL": df[cl_col],
            "CD": df[cd_col]
        })

try:
    from stall_detection import detect_stall
except ImportError:
    detect_stall = None

class AutoGraphApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Auto Graph - Multi-Data Plotter")
        self.root.geometry("1400x900")
        
        self.loaded_data = {} # Path -> DataFrame
        self.colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'orange', 'purple', 'brown']
        
        self.show_stall_var = tk.BooleanVar(value=False)

        self.setup_ui()
        
    def setup_ui(self):
        # Main Layout
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Sidebar
        sidebar = ttk.Frame(main_frame, width=300, padding=10)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        
        ttk.Label(sidebar, text="Data Files", font=("Segoe UI", 12, "bold")).pack(pady=(0, 10))
        
        self.file_list = tk.Listbox(sidebar, selectmode=tk.EXTENDED, height=15)
        self.file_list.pack(fill=tk.X, expand=False)
        
        btn_frame = ttk.Frame(sidebar)
        btn_frame.pack(fill=tk.X, pady=10)
        
        ttk.Button(btn_frame, text="Add Files...", command=self.add_files).pack(side=tk.TOP, fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="Remove Selected", command=self.remove_files).pack(side=tk.TOP, fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="Clear All", command=self.clear_all).pack(side=tk.TOP, fill=tk.X, pady=2)
        
        ttk.Separator(sidebar, orient='horizontal').pack(fill=tk.X, pady=10)
        
        # Options
        ttk.Label(sidebar, text="Options", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Checkbutton(sidebar, text="Show Stall Angle", variable=self.show_stall_var, command=self.update_plots).pack(anchor="w", pady=5)
        
        ttk.Separator(sidebar, orient='horizontal').pack(fill=tk.X, pady=10)

        # Stats Panel
        ttk.Label(sidebar, text="Statistics", font=("Segoe UI", 12, "bold")).pack(pady=(0, 5))
        self.stats_text = tk.Text(sidebar, height=20, width=35, font=("Consolas", 9), state='disabled', bg="#f0f0f0", wrap=tk.WORD)
        self.stats_text.pack(fill=tk.BOTH, expand=True)
        
        ttk.Button(sidebar, text="Refresh Plots", command=self.update_plots).pack(side=tk.BOTTOM, fill=tk.X, pady=10)

        # Plot Area
        plot_frame = ttk.Frame(main_frame)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.fig = Figure(figsize=(10, 8), dpi=100)
        self.ax1 = self.fig.add_subplot(221) # CL vs AoA
        self.ax2 = self.fig.add_subplot(222) # CD vs CL
        self.ax3 = self.fig.add_subplot(223) # CD vs AoA
        self.ax4 = self.fig.add_subplot(224) # Efficiency
        
        self.fig.tight_layout(pad=4.0)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def add_files(self):
        filenames = filedialog.askopenfilenames(
            title="Select Data Files",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
        )
        
        for f in filenames:
            path = Path(f)
            if path not in self.loaded_data:
                try:
                    df = load_data(path)
                    self.loaded_data[path] = df
                    self.file_list.insert(tk.END, path.name)
                except Exception as e:
                    messagebox.showerror("Error Loading File", f"Could not load {path.name}:\n{e}")
        
        self.update_plots()

    def remove_files(self):
        selection = self.file_list.curselection()
        if not selection:
            return
            
        files_to_remove = [self.file_list.get(i) for i in selection]
        
        for i in reversed(selection):
            filename = self.file_list.get(i)
            key_to_del = None
            for key in self.loaded_data:
                if key.name == filename:
                    key_to_del = key
                    break
            
            if key_to_del:
                del self.loaded_data[key_to_del]
            
            self.file_list.delete(i)
            
        self.update_plots()

    def clear_all(self):
        self.loaded_data.clear()
        self.file_list.delete(0, tk.END)
        self.update_plots()

    def update_stats(self, text):
        self.stats_text.configure(state='normal')
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(tk.END, text)
        self.stats_text.configure(state='disabled')

    def update_plots(self):
        self.ax1.clear()
        self.ax2.clear()
        self.ax3.clear()
        self.ax4.clear()
        
        # Set Labels
        self.ax1.set_title("Lift Curve ($C_L$ vs AoA)")
        self.ax1.set_xlabel("AoA (deg)")
        self.ax1.set_ylabel("$C_L$")
        self.ax1.grid(True)
        
        self.ax2.set_title("Drag Polar ($C_L$ vs $C_D$)")
        self.ax2.set_xlabel("$C_D$")
        self.ax2.set_ylabel("$C_L$")
        self.ax2.grid(True)
        
        self.ax3.set_title("Drag Curve ($C_D$ vs AoA)")
        self.ax3.set_xlabel("AoA (deg)")
        self.ax3.set_ylabel("$C_D$")
        self.ax3.grid(True)
        
        self.ax4.set_title("Efficiency ($L/D$ vs AoA)")
        self.ax4.set_xlabel("AoA (deg)")
        self.ax4.set_ylabel("$L/D$")
        self.ax4.grid(True)
        
        stats_str = ""
        show_stall = self.show_stall_var.get()

        if not self.loaded_data:
            self.update_stats("No data loaded.")
            self.canvas.draw()
            return
            
        for i, (path, df) in enumerate(self.loaded_data.items()):
            label = path.stem
            color = self.colors[i % len(self.colors)]
            marker = 'o'
            
            # Sort by AoA for line plots
            df_sorted = df.sort_values("AoA_deg")
            
            # Calculate Stats
            cl_max = df_sorted["CL"].max()
            
            # Efficiency
            df_sorted["Eff"] = df_sorted.apply(lambda row: row["CL"]/row["CD"] if row["CD"] != 0 else 0, axis=1)
            max_eff = df_sorted["Eff"].max()
            
            # Stall Detection
            stall_angle = None
            if detect_stall and len(df_sorted) > 3:
                stall_angle = detect_stall(df_sorted["AoA_deg"].values, df_sorted["CL"].values)
            
            # Fallback stall (max CL angle) if detection fails or not available
            if stall_angle is None:
                 idx_max = df_sorted["CL"].idxmax()
                 stall_angle = df_sorted.loc[idx_max, "AoA_deg"]

            stats_str += f"[{label}]\n"
            stats_str += f"  Max CL: {cl_max:.4f}\n"
            stats_str += f"  Max L/D: {max_eff:.2f}\n"
            stats_str += f"  Stall AoA: {stall_angle:.1f} deg\n\n"

            # 1. CL vs AoA
            self.ax1.plot(df_sorted["AoA_deg"], df_sorted["CL"], marker=marker, color=color, label=label)
            if show_stall and stall_angle is not None:
                self.ax1.axvline(x=stall_angle, color=color, linestyle='--', alpha=0.7)
            
            # 2. CD vs CL
            self.ax2.plot(df_sorted["CD"], df_sorted["CL"], marker=marker, color=color, label=label)
            
            # 3. CD vs AoA
            self.ax3.plot(df_sorted["AoA_deg"], df_sorted["CD"], marker=marker, color=color, label=label)
            
            # 4. Efficiency
            self.ax4.plot(df_sorted["AoA_deg"], df_sorted["Eff"], marker=marker, color=color, label=label)

        self.update_stats(stats_str)

        # Add legends
        self.ax1.legend()
        self.ax2.legend()
        self.ax3.legend()
        self.ax4.legend()
        
        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = AutoGraphApp(root)
    root.mainloop()
