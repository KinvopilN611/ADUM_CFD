import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import sys
import os

# Ensure we can import the logic script
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from vs_auto_jou import generate_vs_journal
except ImportError:
    # If import fails, we might need to copy the logic or ask user to fix path
    # For now, let's assume it works since we just fixed it in the same dir
    pass

class VelocitySweepApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fluent Velocity Sweep Generator")
        self.root.geometry("600x650")
        
        # Variables
        self.case_path = tk.StringVar()
        self.min_vel = tk.DoubleVar(value=10.0)
        self.max_vel = tk.DoubleVar(value=50.0)
        self.n_vel = tk.IntVar(value=5)
        self.angle = tk.DoubleVar(value=0.0)
        self.iterations = tk.IntVar(value=500)
        self.area = tk.DoubleVar(value=0.3889)
        self.length = tk.DoubleVar(value=0.4)
        self.out_dir = tk.StringVar()
        self.jou_dir = tk.StringVar()
        
        self.setup_ui()
        
    def setup_ui(self):
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        ttk.Label(main_frame, text="Velocity Sweep Configuration", font=("Segoe UI", 14, "bold")).pack(pady=(0, 20))
        
        # Form Grid
        form_frame = ttk.Frame(main_frame)
        form_frame.pack(fill=tk.X, expand=True)
        
        row = 0
        
        # Case File
        ttk.Label(form_frame, text="Base Case File (.cas):").grid(row=row, column=0, sticky="w", pady=5)
        ttk.Entry(form_frame, textvariable=self.case_path, width=40).grid(row=row, column=1, padx=5)
        ttk.Button(form_frame, text="Browse...", command=self.browse_case).grid(row=row, column=2)
        row += 1
        
        # Directories
        ttk.Label(form_frame, text="Output Directory:").grid(row=row, column=0, sticky="w", pady=5)
        ttk.Entry(form_frame, textvariable=self.out_dir, width=40).grid(row=row, column=1, padx=5)
        ttk.Button(form_frame, text="Browse...", command=lambda: self.browse_dir(self.out_dir)).grid(row=row, column=2)
        row += 1
        
        ttk.Label(form_frame, text="Journal Directory:").grid(row=row, column=0, sticky="w", pady=5)
        ttk.Entry(form_frame, textvariable=self.jou_dir, width=40).grid(row=row, column=1, padx=5)
        ttk.Button(form_frame, text="Browse...", command=lambda: self.browse_dir(self.jou_dir)).grid(row=row, column=2)
        row += 1
        
        ttk.Separator(form_frame, orient='horizontal').grid(row=row, column=0, columnspan=3, sticky="ew", pady=15)
        row += 1
        
        # Parameters
        params = [
            ("Min Velocity (m/s):", self.min_vel),
            ("Max Velocity (m/s):", self.max_vel),
            ("Number of Velocities:", self.n_vel),
            ("Angle of Attack (deg):", self.angle),
            ("Iterations per Step:", self.iterations),
            ("Reference Area (m^2):", self.area),
            ("Reference Length (m):", self.length)
        ]
        
        for label, var in params:
            ttk.Label(form_frame, text=label).grid(row=row, column=0, sticky="w", pady=5)
            ttk.Entry(form_frame, textvariable=var, width=15).grid(row=row, column=1, sticky="w", padx=5)
            row += 1
            
        # Generate Button
        ttk.Button(main_frame, text="Generate Journal", command=self.generate, style="Accent.TButton").pack(pady=30, fill=tk.X)
        
        # Status
        self.status_var = tk.StringVar()
        ttk.Label(main_frame, textvariable=self.status_var, foreground="green").pack()

    def browse_case(self):
        f = filedialog.askopenfilename(filetypes=[("Fluent Case", "*.cas.h5"), ("All Files", "*.*")])
        if f:
            self.case_path.set(f)
            # Auto-set directories if empty
            p = Path(f)
            if not self.out_dir.get():
                self.out_dir.set(str(p.parent / "data"))
            if not self.jou_dir.get():
                self.jou_dir.set(str(p.parent))

    def browse_dir(self, var):
        d = filedialog.askdirectory()
        if d:
            var.set(d)

    def generate(self):
        try:
            # Validation
            if not self.case_path.get():
                messagebox.showerror("Error", "Please select a base case file.")
                return
                
            # Call generator
            journal = generate_vs_journal(
                case_path=self.case_path.get(),
                min_vel=self.min_vel.get(),
                max_vel=self.max_vel.get(),
                n_vel=self.n_vel.get(),
                angle=self.angle.get(),
                iterations=self.iterations.get(),
                area=self.area.get(),
                length=self.length.get(),
                output_dir=self.out_dir.get(),
                journal_dir=self.jou_dir.get()
            )
            
            self.status_var.set(f"Success! Journal created at: {journal.name}")
            messagebox.showinfo("Success", f"Journal generated successfully:\n{journal}")
            
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.status_var.set("Error occurred.")

if __name__ == "__main__":
    root = tk.Tk()
    # Optional: Set theme if available, or just basic
    try:
        root.tk.call("source", "azure.tcl") # Example if theme exists, otherwise ignore
        root.tk.call("set_theme", "light")
    except:
        pass
        
    app = VelocitySweepApp(root)
    root.mainloop()
