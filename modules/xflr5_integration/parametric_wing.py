# parametric_wing.py
"""
Parametric wing and airfoil definitions.

- CSTAirfoil:      CST (Class/Shape Transformation) airfoil parameterization.
- ParametricWing:  Wing planform geometry with root/tip CSTAirfoil sections.
"""


import numpy as np
from scipy.special import comb
from scipy.optimize import least_squares


class CSTAirfoil:
    """
    Airfoil defined by CST (Class-Shape Transformation) parameters.
    
    The CST method represents upper and lower surfaces as:
        y(x) = C(x) * S(x) + x * dz_te
    where:
        C(x) = x^N1 * (1-x)^N2          (class function, N1=0.5, N2=1.0 for airfoils)
        S(x) = sum(A_i * B_i(x))          (shape function using Bernstein polynomials)
        dz_te = trailing edge thickness    (half-thickness added linearly)
    """

    def __init__(self, au: np.ndarray, al: np.ndarray, dz_te: float = 0.0):
        """
        Args:
            au: Upper surface CST coefficients (array of length n_cst)
            al: Lower surface CST coefficients (array of length n_cst)
            dz_te: Trailing edge half-thickness (default 0 = sharp TE)
        """
        self.au = np.asarray(au, dtype=float)
        self.al = np.asarray(al, dtype=float)
        self.dz_te = float(dz_te)
        self.n_cst = len(self.au)

    # ------------------------------------------------------------------ #
    #  Core CST math
    # ------------------------------------------------------------------ #

    @staticmethod
    def _bernstein(x: np.ndarray, n: int, i: int) -> np.ndarray:
        """Bernstein basis polynomial B_{i,n}(x)."""
        return comb(n, i, exact=True) * x**i * (1.0 - x)**(n - i)

    @staticmethod
    def _class_function(x: np.ndarray, n1: float = 0.5, n2: float = 1.0) -> np.ndarray:
        """
        CST class function for airfoils: C(x) = x^0.5 * (1-x)^1.0
        Enforces round LE (sqrt) and pointed TE.
        """
        return x**n1 * (1.0 - x)**n2

    def _shape_function(self, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
        """Shape function: weighted sum of Bernstein polynomials."""
        n = len(coeffs) - 1
        s = np.zeros_like(x)
        for i, a in enumerate(coeffs):
            s += a * self._bernstein(x, n, i)
        return s

    def _cst_curve(self, x: np.ndarray, coeffs: np.ndarray, te_sign: float) -> np.ndarray:
        """Evaluate one surface: y = C(x)*S(x) + x*dz_te."""
        c = self._class_function(x)
        s = self._shape_function(x, coeffs)
        return c * s + x * te_sign * self.dz_te

    # ------------------------------------------------------------------ #
    #  Public interface
    # ------------------------------------------------------------------ #

    def compute_coords(self, n_points: int = 100) -> tuple:
        """
        Generate airfoil coordinates in Selig ordering
        (upper surface from TE→LE, then lower surface from LE→TE).

        Returns:
            (x, y) — 1-D numpy arrays, total length ≈ 2*n_points - 1
        """
        # Cosine spacing for better LE resolution
        beta = np.linspace(0, np.pi, n_points)
        x = 0.5 * (1.0 - np.cos(beta))  # 0 → 1

        y_upper = self._cst_curve(x, self.au, te_sign=+1.0)
        y_lower = self._cst_curve(x, self.al, te_sign=-1.0)

        # Selig ordering: upper TE→LE, then lower LE→TE (skip duplicate LE)
        x_out = np.concatenate([x[::-1], x[1:]])
        y_out = np.concatenate([y_upper[::-1], y_lower[1:]])

        return x_out, y_out

    def compute_upper(self, x: np.ndarray = None, n_points: int = 100) -> tuple:
        """Return (x, y) for upper surface only."""
        if x is None:
            beta = np.linspace(0, np.pi, n_points)
            x = 0.5 * (1.0 - np.cos(beta))
        y = self._cst_curve(x, self.au, te_sign=+1.0)
        return x, y

    def compute_lower(self, x: np.ndarray = None, n_points: int = 100) -> tuple:
        """Return (x, y) for lower surface only."""
        if x is None:
            beta = np.linspace(0, np.pi, n_points)
            x = 0.5 * (1.0 - np.cos(beta))
        y = self._cst_curve(x, self.al, te_sign=-1.0)
        return x, y

    def max_thickness(self, n_points: int = 200) -> float:
        """Compute maximum thickness / chord ratio."""
        beta = np.linspace(0, np.pi, n_points)
        x = 0.5 * (1.0 - np.cos(beta))
        y_u = self._cst_curve(x, self.au, te_sign=+1.0)
        y_l = self._cst_curve(x, self.al, te_sign=-1.0)
        return float(np.max(y_u - y_l))

    def max_camber(self, n_points: int = 200) -> float:
        """Compute maximum camber / chord ratio."""
        beta = np.linspace(0, np.pi, n_points)
        x = 0.5 * (1.0 - np.cos(beta))
        y_u = self._cst_curve(x, self.au, te_sign=+1.0)
        y_l = self._cst_curve(x, self.al, te_sign=-1.0)
        camber = 0.5 * (y_u + y_l)
        return float(np.max(np.abs(camber)))

    # ------------------------------------------------------------------ #
    #  Fitting from raw coordinates
    # ------------------------------------------------------------------ #

    @classmethod
    def from_coordinates(cls, coords: np.ndarray, n_cst: int = 6) -> 'CSTAirfoil':
        """
        Fit CST coefficients to raw airfoil coordinates.

        Args:
            coords: Nx2 array of (x, y) in Selig format (upper TE→LE, lower LE→TE)
            n_cst: Number of CST coefficients per surface

        Returns:
            Fitted CSTAirfoil instance
        """
        coords = np.asarray(coords, dtype=float)
        x_all, y_all = coords[:, 0], coords[:, 1]

        # Normalize to [0, 1] chord
        x_min, x_max = x_all.min(), x_all.max()
        if x_max - x_min > 1e-12:
            x_all = (x_all - x_min) / (x_max - x_min)
            y_all = y_all / (x_max - x_min)

        # Split into upper and lower surfaces
        x_upper, y_upper, x_lower, y_lower = cls._split_surfaces(x_all, y_all)

        # Trailing edge thickness
        dz_te = 0.5 * abs(y_upper[-1] - y_lower[-1]) if len(x_upper) > 0 and len(x_lower) > 0 else 0.0

        # Fit each surface
        au = cls._fit_surface(x_upper, y_upper, n_cst, te_sign=+1.0, dz_te=dz_te)
        al = cls._fit_surface(x_lower, y_lower, n_cst, te_sign=-1.0, dz_te=dz_te)

        return cls(au, al, dz_te)

    @staticmethod
    def _split_surfaces(x: np.ndarray, y: np.ndarray):
        """
        Split airfoil coordinates into upper and lower surfaces.
        Assumes Selig ordering (upper from TE→LE, then lower from LE→TE).
        Ensures both surfaces start at x=0 and end at x=1.
        """
        # Find the leading edge (minimum x)
        le_idx = np.argmin(x)

        # Upper surface: from LE to TE (reverse the TE→LE ordering)
        x_upper = x[:le_idx + 1][::-1].copy()
        y_upper = y[:le_idx + 1][::-1].copy()

        # Lower surface: from LE to TE
        x_lower = x[le_idx:].copy()
        y_lower = y[le_idx:].copy()

        # Ensure LE point at x=0 exists (prepend if missing)
        if x_upper[0] > 1e-6:
            x_upper = np.concatenate([[0.0], x_upper])
            y_upper = np.concatenate([[0.0], y_upper])
        if x_lower[0] > 1e-6:
            x_lower = np.concatenate([[0.0], x_lower])
            y_lower = np.concatenate([[0.0], y_lower])

        # Ensure TE point at x=1 exists (append if missing)
        if x_upper[-1] < 1.0 - 1e-6:
            x_upper = np.concatenate([x_upper, [1.0]])
            y_upper = np.concatenate([y_upper, [y_upper[-1]]])
        if x_lower[-1] < 1.0 - 1e-6:
            x_lower = np.concatenate([x_lower, [1.0]])
            y_lower = np.concatenate([y_lower, [y_lower[-1]]])

        return x_upper, y_upper, x_lower, y_lower

    @classmethod
    def _fit_surface(cls, x: np.ndarray, y: np.ndarray, n_cst: int,
                     te_sign: float, dz_te: float) -> np.ndarray:
        """
        Fit CST coefficients to one surface via weighted least-squares.
        
        Uses direct fitting: minimize || y - C(x)*S(x) - x*te*dz ||^2
        instead of dividing by C(x), which amplifies LE/TE noise.
        """
        if len(x) < 2:
            return np.zeros(n_cst)

        # Clamp x to avoid exact 0/1 in class function
        x_safe = np.clip(x, 1e-10, 1.0 - 1e-10)

        # Class function values
        c_vals = x_safe**0.5 * (1.0 - x_safe)**1.0

        # Target y minus TE thickness contribution
        y_target = y - x_safe * te_sign * dz_te

        # Build basis matrix: each column is C(x) * B_i(x)
        n = n_cst - 1
        A = np.zeros((len(x_safe), n_cst))
        for i in range(n_cst):
            A[:, i] = c_vals * comb(n, i, exact=True) * x_safe**i * (1.0 - x_safe)**(n - i)

        # Solve: A @ coeffs ≈ y_target  (direct, no division by C(x))
        result = np.linalg.lstsq(A, y_target, rcond=None)
        coeffs = result[0]

        return coeffs

    # ------------------------------------------------------------------ #
    #  Utilities
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        t = self.max_thickness()
        c = self.max_camber()
        return (f"CSTAirfoil(n_cst={self.n_cst}, "
                f"t/c={t:.4f}, camber={c:.4f}, dz_te={self.dz_te:.5f})")

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            'au': self.au.tolist(),
            'al': self.al.tolist(),
            'dz_te': self.dz_te,
            'n_cst': self.n_cst,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'CSTAirfoil':
        """Deserialize from dictionary."""
        return cls(
            au=np.array(d['au']),
            al=np.array(d['al']),
            dz_te=d.get('dz_te', 0.0),
        )


class NACA4Airfoil:
    """
    Airfoil defined by the NACA 4-digit airfoil series parameters.
    m: Maximum camber (fraction of chord, 0.0 to 0.05)
    p: Position of maximum camber (tenths of chord, 0.3 to 0.6)
    t: Maximum thickness (fraction of chord, 0.08 to 0.18)
    """

    def __init__(self, m: float, p: float, t: float, te_thickness_coefficient: float = -0.1015):
        self.m = float(m)
        self.p = float(p)
        self.t = float(t)
        self.te_thickness_coefficient = float(te_thickness_coefficient)

    def compute_coords(self, n_points: int = 101) -> tuple:
        """
        Generate coordinates in Selig ordering.
        """
        # Linear or cosine spacing for x-grid
        beta = np.linspace(0, np.pi, n_points)
        x = 0.5 * (1.0 - np.cos(beta))  # 0 → 1
        
        # Thickness distribution yt
        # -0.1015 is the traditional finite/open TE; -0.1036 closes the TE.
        yt = 5.0 * self.t * (
            0.2969 * np.sqrt(x) -
            0.1260 * x -
            0.3516 * x**2 +
            0.2843 * x**3 +
            self.te_thickness_coefficient * x**4
        )
        
        # Camber line yc and gradient dyc/dx
        if self.m == 0.0 or self.p == 0.0:
            # Symmetric airfoil (NACA 00xx)
            yc = np.zeros_like(x)
            dyc_dx = np.zeros_like(x)
        else:
            yc = np.zeros_like(x)
            dyc_dx = np.zeros_like(x)
            
            # Mask for x < p
            idx_front = x < self.p
            idx_back  = x >= self.p
            
            # Front of the camber line
            yc[idx_front] = (self.m / self.p**2) * (2.0 * self.p * x[idx_front] - x[idx_front]**2)
            dyc_dx[idx_front] = (2.0 * self.m / self.p**2) * (self.p - x[idx_front])
            
            # Back of the camber line (avoid division by 1-p=0 if p=1 but p is usually 0.4)
            p_back = max(1e-6, (1.0 - self.p)**2)
            yc[idx_back] = (self.m / p_back) * ((1.0 - 2.0 * self.p) + 2.0 * self.p * x[idx_back] - x[idx_back]**2)
            dyc_dx[idx_back] = (2.0 * self.m / p_back) * (self.p - x[idx_back])
            
        theta = np.arctan(dyc_dx)
        
        # Upper and lower surfaces
        xu = x - yt * np.sin(theta)
        yu = yc + yt * np.cos(theta)
        
        xl = x + yt * np.sin(theta)
        yl = yc - yt * np.cos(theta)
        
        # Selig ordering: upper TE→LE, then lower LE→TE (skip duplicate LE)
        x_out = np.concatenate([xu[::-1], xl[1:]])
        y_out = np.concatenate([yu[::-1], yl[1:]])
        
        return x_out, y_out

    def max_thickness(self) -> float:
        """Returns the 't' parameter (explicit in NACA 4-digit)."""
        return self.t

    def max_camber(self) -> float:
        """Returns the 'm' parameter."""
        return self.m

    def __repr__(self) -> str:
        return f"NACA4Airfoil(NACA {int(100*self.m)}{int(10*self.p)}{int(100*self.t):02d})"

    def to_dict(self) -> dict:
        return {'m': self.m, 'p': self.p, 't': self.t, 'type': 'naca4'}


# ====================================================================== #
#  ParametricWing — wing geometry with CST airfoil sections
# ====================================================================== #

class ParametricWing:
    """
    Parametric wing definition for use with AVLRunner / XFLR5Runner.
    
    Stores planform geometry (span, chord, sweep, …) plus root & tip
    CSTAirfoil objects.  Provides `get_section_at_span(eta)` for
    linearly interpolated CST sections.
    """

    def __init__(self):
        # Planform geometry
        self.span = 2.0           # Full wing span [m]
        self.root_chord = 0.3     # Root chord [m]
        self.tip_chord = 0.15     # Tip chord [m]
        self.sweep_LE = 5.0       # Leading-edge sweep [deg]
        self.dihedral = 2.0       # Dihedral angle [deg]
        self.twist_root = 0.0     # Root incidence [deg]
        self.twist_tip = -2.0     # Tip twist / washout [deg]

        # Airfoil sections (CSTAirfoil)
        self.airfoil_root: CSTAirfoil = None
        self.airfoil_tip:  CSTAirfoil = None

    # ------------------------------------------------------------------ #
    #  Computed properties
    # ------------------------------------------------------------------ #

    @property
    def taper_ratio(self) -> float:
        """Ratio tip_chord / root_chord."""
        return self.tip_chord / self.root_chord if self.root_chord > 0 else 0.0

    @property
    def wing_area(self) -> float:
        """Planform area (trapezoidal) [m²]."""
        return 0.5 * (self.root_chord + self.tip_chord) * self.span

    @property
    def mean_chord(self) -> float:
        """Mean aerodynamic chord (simple average) [m]."""
        return (self.root_chord + self.tip_chord) / 2.0

    @property
    def aspect_ratio(self) -> float:
        """Geometric aspect ratio  AR = b² / S."""
        s = self.wing_area
        return self.span**2 / s if s > 0 else 0.0

    # ------------------------------------------------------------------ #
    #  Section access (for AVLRunner / XFLR5Runner)
    # ------------------------------------------------------------------ #

    def get_section_at_span(self, eta: float) -> 'CSTAirfoil':
        """
        Return CSTAirfoil at spanwise station eta ∈ [0, 1].
        
        eta = 0  → root
        eta = 1  → tip
        
        Linearly blends root and tip CST coefficients.
        If only one airfoil is set, it is used everywhere.
        """
        if self.airfoil_root is None and self.airfoil_tip is None:
            return None

        if self.airfoil_root is None:
            return self.airfoil_tip
        if self.airfoil_tip is None:
            return self.airfoil_root

        # Determine blending type
        eta = np.clip(eta, 0.0, 1.0)
        
        if isinstance(self.airfoil_root, NACA4Airfoil) and isinstance(self.airfoil_tip, NACA4Airfoil):
            m = (1.0 - eta) * self.airfoil_root.m + eta * self.airfoil_tip.m
            p = (1.0 - eta) * self.airfoil_root.p + eta * self.airfoil_tip.p
            t = (1.0 - eta) * self.airfoil_root.t + eta * self.airfoil_tip.t
            return NACA4Airfoil(m, p, t)
            
        # Linear blend of CST coefficients (Fallback)
        try:
            au = (1.0 - eta) * self.airfoil_root.au + eta * self.airfoil_tip.au
            al = (1.0 - eta) * self.airfoil_root.al + eta * self.airfoil_tip.al
            dz = (1.0 - eta) * self.airfoil_root.dz_te + eta * self.airfoil_tip.dz_te
            return CSTAirfoil(au, al, dz)
        except AttributeError:
            # Mixed types or missing attributes, return root as safest fallback
            return self.airfoil_root

    # ------------------------------------------------------------------ #
    #  Convenience
    # ------------------------------------------------------------------ #

    def get_root_airfoil_coords(self, n_points: int = 100):
        """Return root airfoil coordinates as list of (x, y) tuples."""
        af = self.get_section_at_span(0.0)
        if af is None:
            return None
        x, y = af.compute_coords(n_points)
        return list(zip(x, y))

    def get_tip_airfoil_coords(self, n_points: int = 100):
        """Return tip airfoil coordinates as list of (x, y) tuples."""
        af = self.get_section_at_span(1.0)
        if af is None:
            return None
        x, y = af.compute_coords(n_points)
        return list(zip(x, y))

    # ------------------------------------------------------------------ #
    #  Parameter vector encoding (for optimizers)
    # ------------------------------------------------------------------ #

    # Design parameters and their default bounds
    PARAM_NAMES = ['span', 'taper_ratio', 'sweep_LE', 'dihedral', 'twist_tip']
    PARAM_BOUNDS = np.array([
        [1.0,  3.0],    # span [m]
        [0.3,  0.8],    # taper ratio
        [0.0, 15.0],    # LE sweep [deg]
        [0.0,  6.0],    # dihedral [deg]
        [-6.0, 0.0],    # tip twist / washout [deg]
    ])

    def to_parameter_vector(self) -> np.ndarray:
        """Encode planform as flat numpy array for optimizer."""
        return np.array([
            self.span,
            self.taper_ratio,
            self.sweep_LE,
            self.dihedral,
            self.twist_tip,
        ])

    def from_parameter_vector(self, x: np.ndarray):
        """
        Decode flat numpy array back to wing geometry.
        
        Args:
            x: array of [span, taper_ratio, sweep_LE, dihedral, twist_tip]
        """
        if len(x) >= 31: # Extended vector [span, root_chord, tip_chord, ...]
            self.span       = float(x[0])
            self.root_chord = float(x[1])
            self.tip_chord  = float(x[2])
            self.sweep_LE   = float(x[3])
            self.dihedral   = float(x[4])
            # Assuming twist_root (5), twist_tip (6)
            self.twist_root = float(x[5])
            self.twist_tip  = float(x[6])
        else: # Default 5-param [span, taper_ratio, sweep_LE, dihedral, twist_tip]
            self.span       = float(x[0])
            self.tip_chord  = self.root_chord * float(x[1])  # taper_ratio
            self.sweep_LE   = float(x[2])
            self.dihedral   = float(x[3])
            self.twist_tip  = float(x[4])
        return self

    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        af_root = self.airfoil_root.__class__.__name__ if self.airfoil_root else "None"
        af_tip  = self.airfoil_tip.__class__.__name__  if self.airfoil_tip  else "None"
        return (f"ParametricWing(span={self.span}, AR={self.aspect_ratio:.2f}, "
                f"taper={self.taper_ratio:.2f}, sweep={self.sweep_LE}°, "
                f"root={af_root}, tip={af_tip})")
