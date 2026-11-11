import numpy as np
import sys
import os

try:
    vsp_root = r'C:\Users\Uporabnik\Downloads\OpenVSP-3.47.0-win64'
    
    # Add DLL directory for dependencies
    if hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(vsp_root)
    os.environ['PATH'] = vsp_root + os.pathsep + os.environ['PATH']
    
    # The key insight: we need the PARENT directories of the packages
    python_base = r'C:\Users\Uporabnik\Downloads\OpenVSP-3.47.0-win64\python'
    
    # These are the actual package parent directories
    package_dirs = [
        os.path.join(python_base, 'openvsp'),          # Contains openvsp/openvsp/
        os.path.join(python_base, 'openvsp_config'),   # Contains openvsp_config/openvsp_config/
        os.path.join(python_base, 'degen_geom'),       # Contains degen_geom/degen_geom/
        os.path.join(python_base, 'utilities'),        # Contains utilities/utilities/
    ]
    
    # Clear any existing imports
    for module in ['openvsp', 'openvsp_config', 'degen_geom', 'utilities', '_vsp', '_degen_geom']:
        if module in sys.modules:
            del sys.modules[module]
    
    # Clean sys.path
    sys.path = [p for p in sys.path if 'OpenVSP' not in p]
    
    # Add all package parent directories to sys.path
    for pkg_dir in package_dirs:
        if os.path.exists(pkg_dir):
            sys.path.insert(0, pkg_dir)
            print(f"Added to sys.path: {pkg_dir}")
    
    # Now import openvsp - it will automatically find openvsp_config
    import openvsp as vsp
    
    print("\n✓ openvsp loaded from:", vsp.__file__)
    print("  Module attributes:", len(dir(vsp)))
    print("  Has ClearVSPModel:", hasattr(vsp, "ClearVSPModel"))
    
    if len(dir(vsp)) > 20:
        print("✓ OpenVSP loaded successfully!")
        # Show a few sample functions
        sample_funcs = [name for name in dir(vsp) if not name.startswith('_')][:10]
        print("  Sample functions:", sample_funcs)
    else:
        raise ImportError("OpenVSP module loaded but appears empty")
    
except Exception as e:
    print(f"\nError: OpenVSP could not be loaded: {e}")
    print(f"Current Python version: {sys.version}")
    
    import traceback
    traceback.print_exc()
    vsp = None

import math
import scipy


'''class WingPlanform:
    def __init__(self):
        # Primary parameters
        self.span = 10.0              # meters
        self.root_chord = 2.0         # meters
        self.tip_chord = 0.8          # meters (or use taper_ratio)
        self.sweep_LE = 25.0          # degrees, leading edge
        self.dihedral = 5.0           # degrees
        
        # Derived
        self.taper_ratio = self.tip_chord / self.root_chord
        self.area = self.span * (self.root_chord + self.tip_chord) / 2
        self.aspect_ratio = self.span**2 / self.area
        
        self.kink_chord = 1.5         # meters

def write_airfoil_file(filename, x, y):
    """Writes a simple .dat airfoil coordinate file"""
    with open(filename, 'w') as f:
        f.write(f"{os.path.basename(filename).split('.')[0]}\n")
        for xi, yi in zip(x, y):
            f.write(f"{xi:10.6f} {yi:10.6f}\n")

def write_geometry(filename, surface_points):
    """Simplified geometry exporter (XYZ CSV)"""
    # surface_points is (n_span, n_chord, 3)
    n_span, n_chord, _ = surface_points.shape
    with open(filename, 'w') as f:
        f.write("X, Y, Z\n")
        for i in range(n_span):
            for j in range(n_chord):
                p = surface_points[i,j]
                f.write(f"{p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f}\n")


class CSTAirfoil:
    """
    Kulfan CST parameterization
    Very popular in aerospace - used by Boeing, NASA
    """
    def __init__(self, n_upper=6, n_lower=6):
        # Bernstein polynomial coefficients
        # Fewer = smoother, more = flexible
        self.w_upper = np.array([0.2, 0.3, 0.3, 0.2, 0.1, 0.05])  # 6 coefficients
        self.w_lower = np.array([0.1, 0.15, 0.2, 0.15, 0.1, 0.05])
        
        # Shape class function exponents (airfoil nose/tail)
        self.N1 = 0.5  # LE radius control
        self.N2 = 1.0  # TE thickness control
        
        # Trailing edge thickness
        self.dz_te = 0.0  # Zero for sharp TE
    
    def class_function(self, x):
        """Defines the airfoil class (shape at LE and TE)"""
        return x**self.N1 * (1 - x)**self.N2
    
    def shape_function(self, x, w):
        """Bernstein polynomials weighted by coefficients"""
        n = len(w)
        S = 0
        for i, weight in enumerate(w):
            # Bernstein polynomial of degree n-1
            K = math.comb(n-1, i)
            S += weight * K * x**i * (1-x)**(n-1-i)
        return S
    
    def compute_coords(self, n_points=100):
        """Generate airfoil coordinates"""
        # Cosine spacing for better resolution at LE
        beta = np.linspace(0, np.pi, n_points)
        x = 0.5 * (1 - np.cos(beta))
        
        # Upper surface
        C = self.class_function(x)
        S_upper = self.shape_function(x, self.w_upper)
        y_upper = C * S_upper + x * self.dz_te/2
        
        # Lower surface
        S_lower = self.shape_function(x, self.w_lower)
        y_lower = C * S_lower - x * self.dz_te/2
        
        # Combine (TE → LE → TE)
        x_coords = np.concatenate([x[::-1], x[1:]])
        y_coords = np.concatenate([y_lower[::-1], y_upper[1:]])
        
        return x_coords, y_coords
    
    def set_parameters(self, params):
        """
        Set CST parameters from optimization vector
        params = [w_upper (6), w_lower (6), N1, N2, dz_te]
        """
        n_upper = len(self.w_upper)
        n_lower = len(self.w_lower)
        
        self.w_upper = np.array(params[:n_upper])
        self.w_lower = np.array(params[n_upper:n_upper+n_lower])
        
        if len(params) > n_upper + n_lower:
            self.N1 = params[-3]
            self.N2 = params[-2]
            self.dz_te = params[-1]

# Usage
airfoil = CSTAirfoil()
x, y = airfoil.compute_coords()

# For optimization: 15 parameters total (6+6+3)
design_vector = list(airfoil.w_upper) + list(airfoil.w_lower) + [0.5, 1.0, 0.0]'''

class CSTAirfoil:
    """
    Kulfan CST parameterization
    Very popular in aerospace - used by Boeing, NASA
    """
    def __init__(self, n_upper=6, n_lower=6):
        # Bernstein polynomial coefficients
        # Fewer = smoother, more = flexible
        self.w_upper = np.array([0.2, 0.3, 0.3, 0.2, 0.1, 0.05])  # 6 coefficients
        self.w_lower = np.array([-0.1, -0.15, -0.2, -0.15, -0.1, -0.05])
        
        # Shape class function exponents (airfoil nose/tail)
        self.N1 = 0.5  # LE radius control
        self.N2 = 1.0  # TE thickness control
        
        # Trailing edge thickness
        self.dz_te = 0.0  # Zero for sharp TE
    
    def class_function(self, x):
        """Defines the airfoil class (shape at LE and TE)"""
        return x**self.N1 * (1 - x)**self.N2
    
    def shape_function(self, x, w):
        """Bernstein polynomials weighted by coefficients"""
        n = len(w)
        S = 0
        for i, weight in enumerate(w):
            # Bernstein polynomial of degree n-1
            K = math.comb(n-1, i)
            S += weight * K * x**i * (1-x)**(n-1-i)
        return S
    
    def compute_coords(self, n_points=100):
        """Generate airfoil coordinates"""
        # Cosine spacing for better resolution at LE
        beta = np.linspace(0, np.pi, n_points)
        x = 0.5 * (1 - np.cos(beta))
        
        # Upper surface
        C = self.class_function(x)
        S_upper = self.shape_function(x, self.w_upper)
        y_upper = C * S_upper + x * self.dz_te/2
        
        # Lower surface
        S_lower = self.shape_function(x, self.w_lower)
        y_lower = C * S_lower - x * self.dz_te/2
        
        # Combine (TE → LE → TE)
        x_coords = np.concatenate([x[::-1], x[1:]])
        y_coords = np.concatenate([y_lower[::-1], y_upper[1:]])
        
        return x_coords, y_coords
    
    def set_parameters(self, params):
        """
        Set CST parameters from optimization vector
        params = [w_upper (6), w_lower (6), N1, N2, dz_te]
        """
        n_upper = len(self.w_upper)
        n_lower = len(self.w_lower)
        
        self.w_upper = np.array(params[:n_upper])
        self.w_lower = np.array(params[n_upper:n_upper+n_lower])
        
        if len(params) > n_upper + n_lower:
            self.N1 = params[-3]
            self.N2 = params[-2]
            self.dz_te = params[-1]

def write_airfoil_file(filename, x, y):
    """Writes a simple .dat airfoil coordinate file"""
    with open(filename, 'w') as f:
        f.write(f"{os.path.basename(filename).split('.')[0]}\n")
        for xi, yi in zip(x, y):
            f.write(f"{xi:10.6f} {yi:10.6f}\n")

def write_geometry(filename, surface_points):
    """Simplified geometry exporter (XYZ CSV)"""
    # surface_points is (n_span, n_chord, 3)
    n_span, n_chord, _ = surface_points.shape
    with open(filename, 'w') as f:
        f.write("X, Y, Z\n")
        for i in range(n_span):
            for j in range(n_chord):
                p = surface_points[i,j]
                f.write(f"{p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f}\n")

class ParametricWing:
    """
    Complete parametric wing model
    """
    def __init__(self):
        # Planform
        self.span = 1.0
        self.root_chord = 0.2
        self.tip_chord = 0.1
        self.sweep_LE = 25.0  # degrees
        self.dihedral = 5.0
        
        # Twist distribution (linear or polynomial)
        self.twist_root = 2.0   # degrees
        self.twist_tip = -3.0   # degrees (washout)
        
        # Airfoil sections at different span stations
        self.airfoil_root = CSTAirfoil()
        self.airfoil_root.w_upper = np.array([0.2, 0.3, 0.3, 0.2, 0.1, 0.05])
        
        self.airfoil_tip = CSTAirfoil()
        self.airfoil_tip.w_upper = np.array([0.15, 0.25, 0.25, 0.15, 0.08, 0.03])
        
        # Could add mid-span section for more control
        self.airfoil_mid = None
        
    @property
    def area(self):
        return self.span * (self.root_chord + self.tip_chord) / 2.0
        
    @property
    def aspect_ratio(self):
        return self.span**2 / self.area

    @property
    def taper_ratio(self):
        return self.tip_chord / self.root_chord
        
    def get_section_at_span(self, eta):
        """
        Get airfoil section at spanwise location eta ∈ [0,1]
        0 = root, 1 = tip
        """
        # Linear interpolation of CST coefficients
        # Ensure coefficients are NumPy arrays so arithmetic with floats works
        w_upper = (1-eta) * np.asarray(self.airfoil_root.w_upper) + eta * np.asarray(self.airfoil_tip.w_upper)
        w_lower = (1-eta) * np.asarray(self.airfoil_root.w_lower) + eta * np.asarray(self.airfoil_tip.w_lower)
        
        section = CSTAirfoil()
        section.w_upper = w_upper
        section.w_lower = w_lower
        
        return section
    
    def get_chord_at_span(self, eta):
        """Local chord at spanwise location"""
        return self.root_chord * (1 - eta) + self.tip_chord * eta
    
    def get_twist_at_span(self, eta):
        """Twist angle at spanwise location"""
        # Could use polynomial for non-linear twist
        return self.twist_root * (1 - eta) + self.twist_tip * eta
    
    def get_LE_position(self, eta):
        """
        Leading edge coordinates at spanwise location
        Returns (x, y, z)
        """
        y = eta * self.span / 2  # Spanwise position
        
        # Sweep offset
        x = y * np.tan(np.radians(self.sweep_LE))
        
        # Dihedral offset
        z = y * np.tan(np.radians(self.dihedral))
        
        return x, y, z
    
    def generate_surface(self, n_span=20, n_chord=50):
        """
        Generate 3D wing surface as mesh
        Returns arrays suitable for CAD or CFD meshing
        """
        # Spanwise stations
        eta_stations = np.linspace(0, 1, n_span)
        
        points = []
        
        for eta in eta_stations:
            # Get section geometry
            section = self.get_section_at_span(eta)
            x_2d, y_2d = section.compute_coords(n_chord)
            
            # Scale by local chord
            chord = self.get_chord_at_span(eta)
            x_2d *= chord
            y_2d *= chord
            
            # Apply twist
            twist = self.get_twist_at_span(eta)
            cos_t = np.cos(np.radians(twist))
            sin_t = np.sin(np.radians(twist))
            x_twisted = x_2d * cos_t - y_2d * sin_t
            y_twisted = x_2d * sin_t + y_2d * cos_t
            
            # Position in 3D space
            x_le, y_span, z_le = self.get_LE_position(eta)
            
            # X is chordwise, Y is spanwise, Z is vertical (lift)
            x_3d = x_le + x_twisted
            y_3d = y_span * np.ones_like(x_twisted)
            z_3d = z_le + y_twisted
            
            section_points = np.column_stack([x_3d, y_3d, z_3d])
            points.append(section_points)
        
        return np.array(points)
    
    def export_to_step(self, filename="wing.step"):
        """Export to STEP file for CAD"""
        # Requires pythonOCC or similar
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
        from OCC.Core.GeomAPI import GeomAPI_PointsToBSplineSurface
        # ... implementation details
        pass
    
    def export_to_vtk(self, filename="wing.vtk"):
        """Export to VTK for visualization/meshing"""
        import vtk
        points = self.generate_surface()
        # ... VTK writer code
        pass
    
    def to_parameter_vector(self):
        """
        Flatten all parameters into optimization vector
        """
        params = [
            self.span,
            self.root_chord,
            self.tip_chord,
            self.sweep_LE,
            self.dihedral,
            self.twist_root,
            self.twist_tip,
        ]
        params.extend(self.airfoil_root.w_upper)
        params.extend(self.airfoil_root.w_lower)
        params.extend(self.airfoil_tip.w_upper)
        params.extend(self.airfoil_tip.w_lower)
        
        return np.array(params)
    
    def from_parameter_vector(self, params):
        """
        Set wing from optimization vector
        """
        self.span = params[0]
        self.root_chord = params[1]
        self.tip_chord = params[2]
        self.sweep_LE = params[3]
        self.dihedral = params[4]
        self.twist_root = params[5]
        self.twist_tip = params[6]
        
        idx = 7
        n_cst = len(self.airfoil_root.w_upper)
        # Convert slices to arrays so later arithmetic uses NumPy operations
        self.airfoil_root.w_upper = np.asarray(params[idx:idx+n_cst])
        idx += n_cst
        self.airfoil_root.w_lower = np.asarray(params[idx:idx+n_cst])
        idx += n_cst
        self.airfoil_tip.w_upper = np.asarray(params[idx:idx+n_cst])
        idx += n_cst
        self.airfoil_tip.w_lower = np.asarray(params[idx:idx+n_cst])
        
def wing_to_openvsp(wing, filename="wing.step"):
    """Export wing to OpenVSP with correct parameter names"""
    assert vsp is not None, "OpenVSP not available"

    vsp.ClearVSPModel()
    wing_id = vsp.AddGeom("WING")
    vsp.Update() # Initialize geometry
    
    # Turn off symmetry
    vsp.SetParmVal(wing_id, "Sym_Planar_Flag", "Sym", 0.0)
    
    # === PLANFORM ===
    # Total span (semi-span when symmetry is off)
    vsp.SetParmVal(wing_id, "TotalSpan", "WingGeom", wing.span / 2.0)
    
    # First spanwise segment: Root_Chord / Tip_Chord on XSec_1 (OpenVSP 3.4x; XSecCurve Chord is not the driver)
    vsp.SetParmVal(wing_id, "Root_Chord", "XSec_1", wing.root_chord)
    vsp.SetParmVal(wing_id, "Tip_Chord", "XSec_1", wing.tip_chord)
    vsp.SetParmVal(wing_id, "Sweep", "XSec_1", wing.sweep_LE)
    vsp.SetParmVal(wing_id, "Dihedral", "XSec_1", wing.dihedral)
    
    # Get XSec surface
    xsec_surf = vsp.GetXSecSurf(wing_id, 0)
    
    # Change to file airfoil type
    vsp.ChangeXSecShape(xsec_surf, 0, vsp.XS_FILE_AIRFOIL)
    vsp.ChangeXSecShape(xsec_surf, 1, vsp.XS_FILE_AIRFOIL)
    
    # Write airfoil coordinate files
    x_root, y_root = wing.airfoil_root.compute_coords()
    write_airfoil_file("root.dat", x_root, y_root)
    
    x_tip, y_tip = wing.airfoil_tip.compute_coords()
    write_airfoil_file("tip.dat", x_tip, y_tip)
    
    # Read airfoils - use handles from GetXSec directly
    root_path = os.path.abspath("root.dat")
    tip_path = os.path.abspath("tip.dat")
    
    root_xsec = vsp.GetXSec(xsec_surf, 0)
    tip_xsec = vsp.GetXSec(xsec_surf, 1)
    
    vsp.ReadFileAirfoil(root_xsec, root_path)
    vsp.ReadFileAirfoil(tip_xsec, tip_path)
    
    # Update geometry
    vsp.Update()
    vsp.Update()
    
    # === TESSELLATION (FIX 1) ===
    # Increase surface triangle density for snappyHexMesh snap phase
    # factor of 4-6x from default OpenVSP settings (U=33, W=17)
    vsp.SetParmVal(wing_id, "Tess_U", "Shape", 150) # # FIXED: increased chordwise tessellation for finer LE
    vsp.SetParmVal(wing_id, "Tess_W", "Shape", 80)  # # FIXED: increased spanwise tessellation
    
    # Check for errors
    error_mgr = vsp.ErrorMgrSingleton.getInstance()
    num_errors = error_mgr.GetNumTotalErrors()
    
    if num_errors > 0:
        print(f"\nOpenVSP has {num_errors} errors:")
        for i in range(num_errors):
            err = error_mgr.PopLastError()
            print(f"  Error {err.m_ErrorCode}: {err.m_ErrorString}")
        print("Attempting export anyway...\n")
    
    # Export files
    step_path = os.path.abspath(filename)
    stl_path = step_path.replace(".step", ".stl")
    
    # Remove old files
    for path in [step_path, stl_path]:
        if os.path.exists(path):
            os.remove(path)
    
    # Export
    print(f"Exporting to {step_path}...")
    vsp.ExportFile(step_path, vsp.SET_ALL, vsp.EXPORT_STEP)
    
    print(f"Exporting to {stl_path}...")
    vsp.ExportFile(stl_path, vsp.SET_ALL, vsp.EXPORT_STL)
    
    # Verify files were created
    if os.path.exists(step_path):
        print(f"✓ STEP file created ({os.path.getsize(step_path)} bytes)")
    else:
        print("✗ STEP file NOT created!")
    
    if os.path.exists(stl_path):
        print(f"✓ STL file created ({os.path.getsize(stl_path)} bytes)")
    else:
        print("✗ STL file NOT created!")
    
    return wing_id


def run_mock_cfd(params):
    """
    Realistic mock CFD with physical constraints
    """
    wing = ParametricWing()
    wing.from_parameter_vector(params)
    
    # Planform effects
    ar = wing.aspect_ratio
    sweep = np.radians(wing.sweep_LE)
    taper = wing.taper_ratio
    
    # Airfoil shape proxies (normalized to realistic ranges)
    # Average upper surface height ~ thickness
    avg_upper = np.mean(wing.airfoil_root.w_upper)
    avg_lower = np.mean(wing.airfoil_root.w_lower)
    
    # Thickness proxy (both surfaces contribute)
    thickness = np.clip(avg_upper - avg_lower, 0.05, 0.25)  # 5% to 25% realistic
    
    # Camber proxy (asymmetry)
    camber = np.clip(avg_upper + avg_lower, -0.1, 0.1)  # Realistic camber range
    
    # --- CLmax Model (BOUNDED) ---
    # Base CLmax for clean wing: 1.0 - 1.6
    cl_base = 1.0
    
    # Aspect ratio effect (higher AR = slightly more lift, but diminishing)
    cl_ar = 0.03 * np.clip(ar - 6.0, 0, 6.0)  # Max +0.18 for AR=12
    
    # Sweep penalty (swept wings lose lift)
    cl_sweep = -0.4 * np.sin(sweep)  # Max -0.23 at 35°
    
    # Camber benefit (cambered airfoils have higher CLmax)
    cl_camber = 2.0 * camber  # Max ±0.2
    
    # Thickness effect (optimal around 12-15%)
    cl_thickness = -1.0 * (thickness - 0.12)**2  # Penalty for deviation
    
    # Taper effect (moderate taper is good)
    cl_taper = -0.3 * (taper - 0.5)**2
    
    CLmax = np.clip(
        cl_base + cl_ar + cl_sweep + cl_camber + cl_thickness + cl_taper,
        0.8,   # Minimum (terrible wing)
        1.8    # Maximum (excellent clean wing, no flaps)
    )
    
    # --- L/D Model (BOUNDED) ---
    ld_base = 10.0
    
    # AR is dominant for L/D
    ld_ar = 2.0 * np.clip(ar - 6.0, 0, 6.0)  # Max +12 for AR=12
    
    # Sweep reduces L/D
    ld_sweep = -10.0 * np.sin(sweep)  # Max -5.7 at 35°
    
    # Thickness: thin is better for cruise, but too thin is weak
    ld_thickness = -30.0 * (thickness - 0.10)**2
    
    L_D_max = np.clip(
        ld_base + ld_ar + ld_sweep + ld_thickness,
        5.0,   # Very poor
        25.0   # Excellent (glider-like)
    )
    
    # --- Alpha Stall (BOUNDED) ---
    alpha_stall = np.clip(
        12.0 - 0.15 * wing.sweep_LE + 3.0 * camber,
        8.0,   # Low stall angle
        18.0   # High stall angle
    )
    
    # --- CL0 (Zero-alpha lift) ---
    CL0 = np.clip(
        0.1 + 1.5 * camber,  # Camber dominates
        -0.2,  # Negative camber
        0.4    # High camber
    )
    
    # --- Cm (Pitching moment) ---
    Cm_cruise = np.clip(
        -0.05 - 0.3 * camber - 0.01 * wing.sweep_LE,
        -0.25,  # Nose-down
        0.0     # Neutral
    )
    
    # Add realistic noise (CFD solver uncertainty)
    noise_scale = 0.015
    
    return {
        'CLmax': CLmax + np.random.normal(0, noise_scale),
        'L_D_max': L_D_max + np.random.normal(0, noise_scale * 10),
        'alpha_stall': alpha_stall + np.random.normal(0, 0.3),
        'CL0': CL0 + np.random.normal(0, noise_scale * 0.5),
        'Cm_cruise': Cm_cruise + np.random.normal(0, noise_scale)
    }

"""
if __name__ == "__main__":
    # ... (code commented out)
    pass
"""
