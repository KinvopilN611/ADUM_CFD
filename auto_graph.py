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
import math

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
        self.root.title("Auto Graph - Multi-Data Plotter & Analysis")
        self.root.geometry("1400x900")
        
        self.loaded_data = {} # Path -> DataFrame
        self.colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'orange', 'purple', 'brown']
        
        self.show_stall_var = tk.BooleanVar(value=False)

        # Notebook (Tabs)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Tab 1: Polar Plots
        self.tab_polars = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_polars, text="Aerodynamic Polars")
        self.setup_polars_ui(self.tab_polars)
        
        # Tab 2: Richardson Extrapolation
        self.tab_richardson = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_richardson, text="Richardson Extrapolation")
        self.setup_richardson_ui(self.tab_richardson)
        
        # Hover Annotation
        self.annots = {} # ax -> annotation

    def setup_polars_ui(self, parent):
        # Main Layout
        main_frame = ttk.Frame(parent)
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
        
        # Connect Events
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        self.canvas.mpl_connect("scroll_event", self.on_scroll)

    def setup_richardson_ui(self, parent):
        # Layout: Left Input, Right Plots
        main_frame = ttk.Frame(parent, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left Column: Inputs
        input_frame = ttk.LabelFrame(main_frame, text="Grid Convergence Inputs", padding=15)
        input_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 20))
        
        # Inputs
        self.rich_vars = {
            "f1": tk.DoubleVar(value=0.0), # Fine
            "f2": tk.DoubleVar(value=0.0), # Medium
            "f3": tk.DoubleVar(value=0.0), # Coarse
            "r": tk.DoubleVar(value=2.0)   # Refinement Ratio
        }
        
        labels = [
            ("Fine Grid Value (f1)", "f1"),
            ("Medium Grid Value (f2)", "f2"),
            ("Coarse Grid Value (f3)", "f3"),
            ("Refinement Ratio (r)", "r")
        ]
        
        for i, (text, key) in enumerate(labels):
            ttk.Label(input_frame, text=text).grid(row=i, column=0, sticky="w", pady=5)
            ttk.Entry(input_frame, textvariable=self.rich_vars[key], width=15).grid(row=i, column=1, sticky="e", pady=5)
            
        ttk.Button(input_frame, text="Calculate", command=self.calc_richardson).grid(row=len(labels), column=0, columnspan=2, pady=20, sticky="ew")
        
        # Results Text
        ttk.Label(input_frame, text="Results", font=("Segoe UI", 12, "bold")).grid(row=len(labels)+1, column=0, sticky="w", pady=(10, 5))
        self.rich_res_text = tk.Text(input_frame, height=15, width=40, font=("Consolas", 10), state='disabled', bg="#f0f0f0")
        self.rich_res_text.grid(row=len(labels)+2, column=0, columnspan=2, sticky="nsew")
        
        # Right Column: Plot
        plot_frame = ttk.Frame(main_frame)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.rich_fig = Figure(figsize=(6, 5), dpi=100)
        self.rich_ax = self.rich_fig.add_subplot(111)
        
        self.rich_canvas = FigureCanvasTkAgg(self.rich_fig, master=plot_frame)
        self.rich_canvas.draw()
        self.rich_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        toolbar = NavigationToolbar2Tk(self.rich_canvas, plot_frame)
        toolbar.update()
        self.rich_canvas.get_tk_widget().pack(fill=tk.X)

    def calc_richardson(self):
        try:
            f1 = self.rich_vars["f1"].get()
            f2 = self.rich_vars["f2"].get()
            f3 = self.rich_vars["f3"].get()
            r = self.rich_vars["r"].get()
            
            if r <= 1.0:
                messagebox.showerror("Error", "Refinement ratio must be > 1.0")
                return

            # Check convergence
            epsilon_21 = f2 - f1
            epsilon_32 = f3 - f2
            
            if epsilon_21 == 0:
                 messagebox.showinfo("Info", "Grid converged (f1 == f2).")
                 return

            R = epsilon_21 / epsilon_32
            
            res_str = f"--- Convergence Check ---\n"
            res_str += f"Diff (Med-Fine): {epsilon_21:.6e}\n"
            res_str += f"Diff (Crs-Med):  {epsilon_32:.6e}\n"
            res_str += f"Ratio R: {R:.4f}\n\n"
            
            p = 0.0
            f_exact = 0.0
            gci_21 = 0.0
            
            if 0 < R < 1:
                res_str += "Status: MONOTONIC CONVERGENCE\n"
                
                # Order of Convergence
                p = math.log(epsilon_32 / epsilon_21) / math.log(r)
                res_str += f"Order of Convergence (p): {p:.4f}\n"
                
                # Extrapolated Value
                f_exact = f1 + (f1 - f2) / (r**p - 1)
                res_str += f"Extrapolated Value: {f_exact:.6f}\n"
                
                # GCI
                Fs = 1.25
                gci_21 = Fs * abs((f1 - f2)/f1) / (r**p - 1) * 100
                gci_32 = Fs * abs((f2 - f3)/f2) / (r**p - 1) * 100
                
                res_str += f"GCI (Fine-Med): {gci_21:.4f}%\n"
                res_str += f"GCI (Med-Crs):  {gci_32:.4f}%\n"
                
                # Asymptotic Range Check
                async_check = gci_32 / (gci_21 * r**p)
                res_str += f"Asymptotic Check: {async_check:.4f} (Target ~1.0)\n"
                
                # Plot
                self.plot_richardson(f1, f2, f3, f_exact, r)
                
            elif R < 0:
                res_str += "Status: OSCILLATORY CONVERGENCE\n"
                res_str += "Cannot calculate standard GCI/p.\n"
                self.rich_ax.clear()
                self.rich_ax.plot([1, 2, 3], [f1, f2, f3], 'o-')
                self.rich_ax.set_title("Oscillatory Convergence")
                self.rich_canvas.draw()
                
            else:
                res_str += "Status: DIVERGENCE (R > 1)\n"
                self.rich_ax.clear()
                self.rich_ax.plot([1, 2, 3], [f1, f2, f3], 'o-')
                self.rich_ax.set_title("Divergence")
                self.rich_canvas.draw()
            
            self.rich_res_text.configure(state='normal')
            self.rich_res_text.delete(1.0, tk.END)
            self.rich_res_text.insert(tk.END, res_str)
            self.rich_res_text.configure(state='disabled')
            
        except Exception as e:
            messagebox.showerror("Calculation Error", str(e))

    def plot_richardson(self, f1, f2, f3, f_exact, r):
        self.rich_ax.clear()
        
        # X-axis: Normalized Grid Spacing (h)
        # Fine = 1, Med = r, Coarse = r^2
        h = np.array([1.0, r, r**2])
        vals = np.array([f1, f2, f3])
        
        # Plot data points
        self.rich_ax.plot(h, vals, 'bo-', label="Grid Results")
        
        # Plot extrapolated
        self.rich_ax.plot([0], [f_exact], 'rs', markersize=8, label="Extrapolated (h=0)")
        
        # Fit curve for visualization
        h_fit = np.linspace(0, r**2, 50)
        try:
            p = math.log((f3 - f2) / (f2 - f1)) / math.log(r)
            C = f1 - f_exact
            f_fit = f_exact + C * (h_fit ** p)
            self.rich_ax.plot(h_fit, f_fit, 'g--', alpha=0.5, label="Richardson Curve")
        except:
            pass

        self.rich_ax.set_xlabel("Normalized Grid Spacing (h)")
        self.rich_ax.set_ylabel("Value")
        self.rich_ax.set_title("Richardson Extrapolation")
        self.rich_ax.legend()
        self.rich_ax.grid(True)
        self.rich_canvas.draw()

    # --- Event Handlers ---
    def on_scroll(self, event):
        if event.inaxes:
            ax = event.inaxes
            scale = 1.1 if event.button == 'up' else 0.9
            
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            
            xcenter = (xlim[0] + xlim[1]) / 2
            ycenter = (ylim[0] + ylim[1]) / 2
            
            new_width = (xlim[1] - xlim[0]) * scale
            new_height = (ylim[1] - ylim[0]) * scale
            
            ax.set_xlim([xcenter - new_width/2, xcenter + new_width/2])
            ax.set_ylim([ycenter - new_height/2, ycenter + new_height/2])
            
            self.canvas.draw_idle()

    def on_hover(self, event):
        if event.inaxes:
            ax = event.inaxes
            
            # Initialize annotation for this axis if not exists
            if ax not in self.annots:
                self.annots[ax] = ax.annotate("", xy=(0,0), xytext=(20,20), textcoords="offset points",
                                             bbox=dict(boxstyle="round", fc="w"),
                                             arrowprops=dict(arrowstyle="->"))
                self.annots[ax].set_visible(False)
            
            annot = self.annots[ax]
            found = False
            
            for line in ax.get_lines():
                # Skip lines without labels or internal lines (like axvline)
                if not line.get_label() or line.get_label().startswith("_"):
                    continue
                    
                if line.contains(event)[0]:
                    xdata, ydata = line.get_data()
                    # Find closest point
                    dist = np.sqrt((xdata - event.xdata)**2 + (ydata - event.ydata)**2)
                    idx = np.argmin(dist)
                    
                    annot.xy = (xdata[idx], ydata[idx])
                    text = f"{line.get_label()}\nX: {xdata[idx]:.4f}\nY: {ydata[idx]:.4f}"
                    annot.set_text(text)
                    annot.set_visible(True)
                    self.canvas.draw_idle()
                    found = True
                    break
            
            if not found and annot.get_visible():
                annot.set_visible(False)
                self.canvas.draw_idle()

    # --- Existing Methods ---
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
        
        # Clear annotations cache since axes are cleared
        self.annots.clear()
        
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
