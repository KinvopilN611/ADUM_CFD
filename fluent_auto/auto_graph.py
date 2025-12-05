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
    from fluent_auto.auto_extract import process_folder
except ImportError:
    # Try importing directly if we are inside the directory
    try:
        from fluent_auto_data import load_data
        from auto_extract import process_folder
    except ImportError:
        # Fallback if running from a different location or if import fails
        def load_data(path: Path):
            df = pd.read_csv(path)
            # Simple column mapping fallback
            cols = {c.lower(): c for c in df.columns}
            aoa_col = next((c for k, c in cols.items() if "aoa" in k), None)
            cl_col = next((c for k, c in cols.items() if "cl" in k), None)
            cd_col = next((c for k, c in cols.items() if "cd" in k), None)
            vel_col = next((c for k, c in cols.items() if "vel" in k or "speed" in k), None)
            
            if not all([aoa_col, cl_col, cd_col]):
                 raise ValueError("Could not find AoA, CL, CD columns")
                 
            out_data = {
                "AoA_deg": pd.to_numeric(df[aoa_col], errors='coerce'),
                "CL": pd.to_numeric(df[cl_col], errors='coerce'),
                "CD": pd.to_numeric(df[cd_col], errors='coerce')
            }
            if vel_col:
                out_data["Velocity"] = pd.to_numeric(df[vel_col], errors='coerce')
            else:
                out_data["Velocity"] = np.nan
                
            return pd.DataFrame(out_data).dropna(subset=["AoA_deg", "CL", "CD"])
            
        def process_folder(folder_path):
            raise ImportError("Could not import auto_extract. Please ensure fluent_auto package is in path.")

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
        
        # Tab 2: Velocity Sweep
        self.tab_velocity = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_velocity, text="Velocity Sweep")
        self.setup_velocity_ui(self.tab_velocity)

        # Tab 3: Richardson Extrapolation
        self.tab_richardson = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_richardson, text="Richardson Extrapolation")
        self.setup_richardson_ui(self.tab_richardson)
        
        # Hover Annotation
        self.annots = {} # ax -> annotation
        self.pan_start = None # For panning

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
        ttk.Separator(btn_frame, orient='horizontal').pack(fill=tk.X, pady=5)
        ttk.Button(btn_frame, text="Reset View", command=self.update_plots).pack(side=tk.TOP, fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="Save Figure", command=self.save_figure).pack(side=tk.TOP, fill=tk.X, pady=2)
        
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
        
        # Connect Events
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        self.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("button_release_event", self.on_release)

    def setup_velocity_ui(self, parent):
        # Layout similar to Polars but for Velocity
        main_frame = ttk.Frame(parent)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Sidebar for Velocity Tab
        sidebar = ttk.Frame(main_frame, width=250, padding=10)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        
        ttk.Label(sidebar, text="Velocity Data", font=("Segoe UI", 12, "bold")).pack(pady=(0, 10))
        
        ttk.Button(sidebar, text="Extract Data from Folder...", command=self.extract_velocity_data).pack(fill=tk.X, pady=5)
        ttk.Separator(sidebar, orient='horizontal').pack(fill=tk.X, pady=10)
        
        ttk.Label(sidebar, text="Loaded Files:", font=("Segoe UI", 10)).pack(anchor="w")
        # We can share the file list or have a separate one. For simplicity, let's share the main loaded data
        # but maybe just show a label saying "Use Main Tab to Manage Files" or similar?
        # Or just replicate the add/remove buttons?
        # Let's just add a button to add files here too, calling the same method.
        ttk.Button(sidebar, text="Add CSV Files...", command=self.add_files).pack(fill=tk.X, pady=2)
        
        # Plot Area
        plot_frame = ttk.Frame(main_frame)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.fig_vel = Figure(figsize=(10, 8), dpi=100)
        self.ax_v1 = self.fig_vel.add_subplot(221) # CL vs Velocity
        self.ax_v2 = self.fig_vel.add_subplot(222) # CD vs Velocity
        self.ax_v3 = self.fig_vel.add_subplot(223) # Eff vs Velocity
        self.ax_v4 = self.fig_vel.add_subplot(224) # Empty or other
        
        self.fig_vel.tight_layout(pad=4.0)
        
        self.canvas_vel = FigureCanvasTkAgg(self.fig_vel, master=plot_frame)
        self.canvas_vel.draw()
        self.canvas_vel.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        toolbar = NavigationToolbar2Tk(self.canvas_vel, plot_frame)
        toolbar.update()
        
        # Connect Events
        self.canvas_vel.mpl_connect("motion_notify_event", self.on_hover)
        self.canvas_vel.mpl_connect("scroll_event", self.on_scroll)
        self.canvas_vel.mpl_connect("button_press_event", self.on_press)
        self.canvas_vel.mpl_connect("button_release_event", self.on_release)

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
        
        # Connect Events for Richardson
        self.rich_canvas.mpl_connect("scroll_event", self.on_scroll)
        self.rich_canvas.mpl_connect("button_press_event", self.on_press)
        self.rich_canvas.mpl_connect("button_release_event", self.on_release)
        self.rich_canvas.mpl_connect("motion_notify_event", self.on_drag) # Reuse drag/hover logic if needed, but Richardson usually doesn't need complex hover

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
            
            cur_xlim = ax.get_xlim()
            cur_ylim = ax.get_ylim()
            
            xdata = event.xdata
            ydata = event.ydata
            
            if xdata is None or ydata is None:
                return

            # Calculate new limits centered on cursor
            x_left = xdata - cur_xlim[0]
            x_right = cur_xlim[1] - xdata
            y_bottom = ydata - cur_ylim[0]
            y_top = cur_ylim[1] - ydata
            
            ax.set_xlim([xdata - x_left*scale, xdata + x_right*scale])
            ax.set_ylim([ydata - y_bottom*scale, ydata + y_top*scale])
            
            event.canvas.draw_idle()

    def on_press(self, event):
        if event.dblclick and event.button == 1 and event.inaxes:
            if event.inaxes == self.ax1:
                self.open_full_screen_graph("CL-AoA")
            elif event.inaxes == self.ax2:
                self.open_full_screen_graph("CL-CD")
            elif event.inaxes == self.ax3:
                self.open_full_screen_graph("CD-AoA")
            elif event.inaxes == self.ax4:
                self.open_full_screen_graph("Eff-AoA")
            elif event.inaxes == self.ax_v1:
                self.open_full_screen_graph("CL-Vel")
            elif event.inaxes == self.ax_v2:
                self.open_full_screen_graph("CD-Vel")
            elif event.inaxes == self.ax_v3:
                self.open_full_screen_graph("Eff-Vel")
            return

        if event.button == 3 and event.inaxes: # Right click
            self.pan_start = dict(x=event.xdata, y=event.ydata, ax=event.inaxes, 
                                  xlim=event.inaxes.get_xlim(), ylim=event.inaxes.get_ylim())

    def on_release(self, event):
        self.pan_start = None

    def on_drag(self, event):
        # Separate drag handler for Richardson if needed, or shared
        if self.pan_start and event.inaxes == self.pan_start['ax']:
             dx = event.xdata - self.pan_start['x']
             dy = event.ydata - self.pan_start['y']
             
             # Panning moves the view, so we shift limits opposite to drag
             # But wait, if we shift limits, xdata changes!
             # Correct way for panning is complex with dynamic xdata.
             # Simpler: Calculate delta in screen coords or relative coords?
             # Actually, simpler approach:
             # New center = Old center - delta
             # But delta depends on current scale.
             
             # Let's use the initial limits and shift by the difference between initial click and current pos
             # But current pos changes as we shift limits.
             # Standard pan uses pixel delta.
             pass

    def on_hover(self, event):
        # Handle Panning
        if self.pan_start:
            if event.inaxes != self.pan_start['ax']:
                return
            
            ax = self.pan_start['ax']
            
            dx = event.xdata - self.pan_start['x']
            dy = event.ydata - self.pan_start['y']
            
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            
            ax.set_xlim(xlim - dx)
            ax.set_ylim(ylim - dy)
            event.canvas.draw_idle()
            return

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

    def extract_velocity_data(self):
        folder_path = filedialog.askdirectory(title="Select Folder with .frp files")
        if not folder_path:
            return
            
        try:
            df = process_folder(folder_path)
            if df is not None and not df.empty:
                # Save to CSV
                save_path = Path(folder_path) / "velocity_sweep_data.csv"
                df.to_csv(save_path, index=False)
                
                # Load it
                self.loaded_data[save_path] = df
                self.file_list.insert(tk.END, save_path.name)
                self.update_plots()
                
                messagebox.showinfo("Success", f"Extracted data saved to {save_path.name} and loaded.")
            else:
                messagebox.showwarning("No Data", "No valid data found in the selected folder.")
        except Exception as e:
            messagebox.showerror("Extraction Error", str(e))

    def save_figure(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("PDF Document", "*.pdf"), ("All Files", "*.*")]
        )
        if file_path:
            try:
                self.fig.savefig(file_path, dpi=300)
                messagebox.showinfo("Success", f"Figure saved to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Could not save figure:\n{e}")

    def update_stats(self, text):
        self.stats_text.configure(state='normal')
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(tk.END, text)
        self.stats_text.configure(state='disabled')

    def update_plots(self):
        # Calculate Stats
        stats_str = ""
        if not self.loaded_data:
            self.update_stats("No data loaded.")
        else:
            for i, (path, df) in enumerate(self.loaded_data.items()):
                label = path.stem
                
                # Ensure numeric
                try:
                    df["AoA_deg"] = pd.to_numeric(df["AoA_deg"], errors='coerce')
                    df["CL"] = pd.to_numeric(df["CL"], errors='coerce')
                    df["CD"] = pd.to_numeric(df["CD"], errors='coerce')
                    if "Velocity" in df.columns:
                        df["Velocity"] = pd.to_numeric(df["Velocity"], errors='coerce')
                    df = df.dropna(subset=["AoA_deg", "CL", "CD"])
                except Exception as e:
                    print(f"Error converting data for {path}: {e}")
                    continue

                df_sorted = df.sort_values("AoA_deg")
                
                cl_max = df_sorted["CL"].max()
                
                # Efficiency
                df_sorted["Eff"] = df_sorted.apply(lambda row: row["CL"]/row["CD"] if row["CD"] != 0 else 0, axis=1)
                max_eff = df_sorted["Eff"].max()
                
                # Stall Detection
                stall_angle = None
                if detect_stall and len(df_sorted) > 3:
                    stall_angle = detect_stall(df_sorted["AoA_deg"].values, df_sorted["CL"].values)
                
                if stall_angle is None and not df_sorted.empty:
                     idx_max = df_sorted["CL"].idxmax()
                     stall_angle = df_sorted.loc[idx_max, "AoA_deg"]
                elif stall_angle is None:
                     stall_angle = 0.0 # Default fallback

                stats_str += f"[{label}]\n"
                stats_str += f"  Max CL: {cl_max:.4f}\n"
                stats_str += f"  Max L/D: {max_eff:.2f}\n"
                stats_str += f"  Stall AoA: {stall_angle:.1f} deg\n\n"
        
        self.update_stats(stats_str)

        self.draw_graph(self.ax1, "CL-AoA")
        self.draw_graph(self.ax2, "CL-CD")
        self.draw_graph(self.ax3, "CD-AoA")
        self.draw_graph(self.ax4, "Eff-AoA")
        
        # Add legends
        self.ax1.legend()
        self.ax2.legend()
        self.ax3.legend()
        self.ax4.legend()
        
        self.canvas.draw()
        
        # Update Velocity Plots
        self.draw_velocity_graph(self.ax_v1, "CL-Vel")
        self.draw_velocity_graph(self.ax_v2, "CD-Vel")
        self.draw_velocity_graph(self.ax_v3, "Eff-Vel")
        self.ax_v4.clear() # Clear unused for now
        self.ax_v4.axis('off')
        
        self.ax_v1.legend()
        self.ax_v2.legend()
        self.ax_v3.legend()
        
        self.canvas_vel.draw()

    def draw_graph(self, ax, graph_type):
        ax.clear()
        
        # Set Labels
        if graph_type == "CL-AoA":
            ax.set_title("Lift Curve ($C_L$ vs AoA)")
            ax.set_xlabel("AoA (deg)")
            ax.set_ylabel("$C_L$")
        elif graph_type == "CL-CD":
            ax.set_title("Drag Polar ($C_L$ vs $C_D$)")
            ax.set_xlabel("$C_D$")
            ax.set_ylabel("$C_L$")
        elif graph_type == "CD-AoA":
            ax.set_title("Drag Curve ($C_D$ vs AoA)")
            ax.set_xlabel("AoA (deg)")
            ax.set_ylabel("$C_D$")
        elif graph_type == "Eff-AoA":
            ax.set_title("Efficiency ($L/D$ vs AoA)")
            ax.set_xlabel("AoA (deg)")
            ax.set_ylabel("$L/D$")
        elif graph_type == "CL-Vel":
            ax.set_title("Lift vs Velocity")
            ax.set_xlabel("Velocity (m/s)")
            ax.set_ylabel("$C_L$")
        elif graph_type == "CD-Vel":
            ax.set_title("Drag vs Velocity")
            ax.set_xlabel("Velocity (m/s)")
            ax.set_ylabel("$C_D$")
        elif graph_type == "Eff-Vel":
            ax.set_title("Efficiency vs Velocity")
            ax.set_xlabel("Velocity (m/s)")
            ax.set_ylabel("$L/D$")
            
        ax.grid(True)
        
        if not self.loaded_data:
            return

        show_stall = self.show_stall_var.get()
        
        for i, (path, df) in enumerate(self.loaded_data.items()):
            label = path.stem
            color = self.colors[i % len(self.colors)]
            marker = 'o'
            
            # Sort by AoA for line plots
            df_sorted = df.sort_values("AoA_deg")
            
            # Efficiency
            df_sorted["Eff"] = df_sorted.apply(lambda row: row["CL"]/row["CD"] if row["CD"] != 0 else 0, axis=1)
            
            # Stall Detection
            stall_angle = None
            if graph_type == "CL-AoA" and show_stall:
                 if detect_stall and len(df_sorted) > 3:
                    stall_angle = detect_stall(df_sorted["AoA_deg"].values, df_sorted["CL"].values)
                 if stall_angle is None:
                     idx_max = df_sorted["CL"].idxmax()
                     stall_angle = df_sorted.loc[idx_max, "AoA_deg"]

            if graph_type == "CL-AoA":
                ax.plot(df_sorted["AoA_deg"], df_sorted["CL"], marker=marker, color=color, label=label)
                if show_stall and stall_angle is not None:
                    ax.axvline(x=stall_angle, color=color, linestyle='--', alpha=0.7)
            elif graph_type == "CL-CD":
                ax.plot(df_sorted["CD"], df_sorted["CL"], marker=marker, color=color, label=label)
            elif graph_type == "CD-AoA":
                ax.plot(df_sorted["AoA_deg"], df_sorted["CD"], marker=marker, color=color, label=label)
            elif graph_type == "Eff-AoA":
                ax.plot(df_sorted["AoA_deg"], df_sorted["Eff"], marker=marker, color=color, label=label)
            
    def draw_velocity_graph(self, ax, graph_type):
        ax.clear()
        
        # Set Labels
        if graph_type == "CL-Vel":
            ax.set_title("Lift vs Velocity")
            ax.set_xlabel("Velocity (m/s)")
            ax.set_ylabel("$C_L$")
        elif graph_type == "CD-Vel":
            ax.set_title("Drag vs Velocity")
            ax.set_xlabel("Velocity (m/s)")
            ax.set_ylabel("$C_D$")
        elif graph_type == "Eff-Vel":
            ax.set_title("Efficiency vs Velocity")
            ax.set_xlabel("Velocity (m/s)")
            ax.set_ylabel("$L/D$")
            
        ax.grid(True)
        
        if not self.loaded_data:
            return
            
        for i, (path, df) in enumerate(self.loaded_data.items()):
            if "Velocity" not in df.columns or df["Velocity"].isnull().all():
                continue
                
            label = path.stem
            color = self.colors[i % len(self.colors)]
            marker = 'o'
            
            df_sorted = df.sort_values("Velocity")
            df_sorted["Eff"] = df_sorted.apply(lambda row: row["CL"]/row["CD"] if row["CD"] != 0 else 0, axis=1)
            
            if graph_type == "CL-Vel":
                ax.plot(df_sorted["Velocity"], df_sorted["CL"], marker=marker, color=color, label=label)
            elif graph_type == "CD-Vel":
                ax.plot(df_sorted["Velocity"], df_sorted["CD"], marker=marker, color=color, label=label)
            elif graph_type == "Eff-Vel":
                ax.plot(df_sorted["Velocity"], df_sorted["Eff"], marker=marker, color=color, label=label)

    def open_full_screen_graph(self, graph_type):
        new_window = tk.Toplevel(self.root)
        new_window.title(f"Full Screen View - {graph_type}")
        new_window.geometry("1000x800")
        
        # Plot Frame
        plot_frame = ttk.Frame(new_window)
        plot_frame.pack(fill=tk.BOTH, expand=True)
        
        fig = Figure(figsize=(10, 8), dpi=100)
        ax = fig.add_subplot(111)
        
        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        # Toolbar
        toolbar = NavigationToolbar2Tk(canvas, plot_frame)
        toolbar.update()
        # Note: NavigationToolbar2Tk packs itself. We don't need to pack it again usually, 
        # but let's make sure it's visible.
        
        if "Vel" in graph_type:
             self.draw_velocity_graph(ax, graph_type)
        else:
             self.draw_graph(ax, graph_type)
        ax.legend()
        canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = AutoGraphApp(root)
    root.mainloop()
