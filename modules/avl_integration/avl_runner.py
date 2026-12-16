import os
import subprocess
import tempfile
import uuid
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Any, Tuple
import time
from binary_paths import AVL_DEFAULT_PATH, BinaryResolutionError, resolve_avl_path

logger = logging.getLogger(__name__)


def format_cdcl_block(cdcl_points: Optional[Tuple[float, float, float, float, float, float]]) -> str:
    """Format AVL CDCL data as: CL1 CD1 CL2 CD2 CL3 CD3."""
    if cdcl_points is None:
        return ""
    if len(cdcl_points) != 6:
        return ""
    values = tuple(float(value) for value in cdcl_points)
    if not all(np.isfinite(value) for value in values):
        return ""
    cl1, cd1, cl2, cd2, cl3, cd3 = values
    if not (cd1 > 0.0 and cd2 > 0.0 and cd3 > 0.0):
        return ""
    if not (cl1 < cl2 < cl3):
        return ""
    return f"CDCL\n{cl1:.10g} {cd1:.10g} {cl2:.10g} {cd2:.10g} {cl3:.10g} {cd3:.10g}"


class AVLRunner:
    """
    Wrapper for AVL (Athena Vortex Lattice) batch mode analysis.
    """

    def __init__(self, avl_path: str = AVL_DEFAULT_PATH, work_dir: str = "./avl_temp", 
                 keep_files: bool = False):
        self.avl_path = avl_path
        self.work_dir = Path(work_dir)
        self.keep_files = keep_files
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def analyze(self, wing: Any, v_inf: float = 20.0, rho: float = 1.225,
                alpha_start: float = 0.0, alpha_end: float = 20.0, 
                alpha_step: float = 1.0,
                cdcl_root: Optional[Tuple[float, float, float, float, float, float]] = None,
                cdcl_tip: Optional[Tuple[float, float, float, float, float, float]] = None) -> Optional[Dict[str, Any]]:
        """
        Run AVL analysis on a wing.
        
        Args:
            wing: ParametricWing object
            v_inf: Freestream velocity (m/s)
            rho: Air density (kg/m³)
            alpha_start/end/step: Angle of attack sweep range (degrees)
            
        Returns:
            Dict with CLmax, L_D_max, alpha_stall, CL0, Cm_cruise, time
        """
        job_id = str(uuid.uuid4())[:8]
        project_name = f"wing_{job_id}"
        
        avl_file = self.work_dir / f"{project_name}.avl"
        run_file = self.work_dir / f"{project_name}.run"
        polar_file = self.work_dir / f"{project_name}_polar.txt"
        forces_file = self.work_dir / f"{project_name}_forces.txt"
        
        start_time = time.time()
        preserve_work_dir = False

        try:
            # 1. Generate AVL geometry (now with real airfoils!)
            self._generate_avl_geometry(
                wing,
                avl_file,
                project_name,
                cdcl_root=cdcl_root,
                cdcl_tip=cdcl_tip,
            )

            # 2. Generate run script
            self._generate_run_file(avl_file, run_file, forces_file, 
                                   alpha_start, alpha_end, alpha_step,
                                   v_inf, rho)

            # 3. Execute AVL
            success = self._run_avl(run_file, polar_file)
            if not success:
                preserve_work_dir = True
                logger.error("AVL execution failed. Preserving AVL work directory: %s", self.work_dir.resolve())
                return None

            # 4. Parse results
            results = self._parse_results(polar_file)
            if results is None:
                preserve_work_dir = True
                logger.error("AVL parsing failed. Preserving AVL work directory: %s", self.work_dir.resolve())
            
            if results:
                results['time'] = time.time() - start_time
                logger.info(f"AVL analysis complete: CLmax={results['CLmax']:.4f}, "
                          f"L/D={results['L_D_max']:.2f}, time={results['time']:.2f}s")
            
            return results

        except Exception as e:
            preserve_work_dir = True
            logger.error("AVL analysis failed: %s. Preserving AVL work directory: %s",
                         e, self.work_dir.resolve())
            return None
            
        finally:
            if not self.keep_files and not preserve_work_dir:
                self._cleanup([avl_file, run_file, polar_file, forces_file])

    def _generate_avl_geometry(
        self,
        wing: Any,
        avl_file: Path,
        project_name: str,
        cdcl_root: Optional[Tuple[float, float, float, float, float, float]] = None,
        cdcl_tip: Optional[Tuple[float, float, float, float, float, float]] = None,
    ):
        """
        Generate AVL geometry file with REAL airfoil coordinates from CST.
        """
        try:
            span = wing.span
            root_chord = wing.root_chord
            tip_chord = wing.tip_chord
            sweep_LE = wing.sweep_LE
            dihedral = wing.dihedral
            twist_root = wing.twist_root
            twist_tip = wing.twist_tip
            
            # Get actual CST airfoil sections
            airfoil_root = wing.get_section_at_span(0.0)
            airfoil_tip = wing.get_section_at_span(1.0)
            
        except AttributeError as e:
            logger.error(f"Wing missing required attributes: {e}")
            # Fallback for testing
            span, root_chord, tip_chord = 2.0, 0.3, 0.15
            sweep_LE, dihedral = 5.0, 2.0
            twist_root, twist_tip = 0.0, -2.0
            airfoil_root = airfoil_tip = None

        # Reference dimensions
        s_ref = (root_chord + tip_chord) * span / 2.0  # Wing area
        c_ref = (root_chord + tip_chord) / 2.0          # Mean chord
        b_ref = span                                     # Wing span

        # Section positions
        y_root = 0.0
        y_tip = span / 2.0
        
        # Correct sweep calculation
        x_tip = y_tip * np.tan(np.radians(sweep_LE))
        z_tip = y_tip * np.tan(np.radians(dihedral))

        # Write AVL file
        content = [
            f"{project_name}",
            "#Mach",
            "0.0",
            "#IYsym   IZsym   Zsym",
            " 1       0       0.0",
            "#Sref    Cref    Bref",
            f"{s_ref:.6f}  {c_ref:.6f}  {b_ref:.6f}",
            "#Xref    Yref    Zref",
            "0.0      0.0     0.0",
            "#",
            "# Main Wing",
            "SURFACE",
            "Wing",
            "#Nchordwise  Cspace  Nspanwise  Sspace",
            "12           1.0     20         1.0",
            "",
            "ANGLE",
            "0.0",
            "#",
            "# Root section",
            "SECTION",
            "#Xle    Yle      Zle    Chord   Ainc",
            f"0.0     {y_root:.6f}  0.0    {root_chord:.6f}  {twist_root:.4f}",
        ]
        
        # Add root airfoil
        if airfoil_root is not None:
            airfoil_file = self._write_airfoil_dat(airfoil_root, 
                                                   avl_file.parent / f"{project_name}_root.dat")
            content.append(f"AFILE")
            content.append(f"{airfoil_file.name}")
        else:
            content.append("NACA")
            content.append("0012")
        root_cdcl_block = format_cdcl_block(cdcl_root)
        if root_cdcl_block:
            content.append(root_cdcl_block)
        
        content.extend([
            "#",
            "# Tip section",
            "SECTION",
            "#Xle    Yle      Zle    Chord   Ainc",
            f"{x_tip:.6f}  {y_tip:.6f}  {z_tip:.6f}  {tip_chord:.6f}  {twist_tip:.4f}",
        ])
        
        # Add tip airfoil
        if airfoil_tip is not None:
            airfoil_file = self._write_airfoil_dat(airfoil_tip,
                                                   avl_file.parent / f"{project_name}_tip.dat")
            content.append("AFILE")
            content.append(f"{airfoil_file.name}")
        else:
            content.append("NACA")
            content.append("0012")
        tip_cdcl_block = format_cdcl_block(cdcl_tip)
        if tip_cdcl_block:
            content.append(tip_cdcl_block)
        
        # Write geometry file
        with open(avl_file, 'w', encoding='utf-8') as f:
            f.write("\n".join(content) + "\n")
    
    def _write_airfoil_dat(self, airfoil, dat_file: Path) -> Path:
        """
        Write CST airfoil coordinates to Selig format .dat file for AVL.
        """
        x, y = airfoil.compute_coords(n_points=100)
        
        with open(dat_file, 'w') as f:
            f.write(f"{dat_file.stem}\n")  # Header
            for xi, yi in zip(x, y):
                f.write(f"{xi:.6f}  {yi:.6f}\n")
        
        return dat_file

    def _generate_run_file(self, avl_file: Path, run_file: Path, forces_file: Path,
                          a_start: float, a_end: float, a_step: float,
                          v_inf: float, rho: float):
        """
        Generate AVL command script for alpha sweep.
        """
        # Calculate alpha values
        alphas = np.arange(a_start, a_end + a_step * 0.1, a_step)
        
        commands = [
            f"LOAD {avl_file.name}",  # Load geometry
            "OPER",                    # Enter OPER menu
        ]
        
        # Alpha sweep
        for alpha in alphas:
            commands.extend([
                f"A A {alpha:.4f}",     # Set alpha
                "X",                   # Execute analysis
            ])
        
        commands.extend([
            "",
            "QUIT",                    # Quit AVL
        ])
        
        with open(run_file, 'w', encoding='utf-8') as f:
            f.write("\n".join(commands) + "\n")

    def _run_avl(self, run_file: Path, output_file: Path) -> bool:
        """
        Execute AVL with input script and show output in real-time.
        """
        try:
            try:
                resolved_avl_path = resolve_avl_path(self.avl_path)
            except BinaryResolutionError as exc:
                logger.error(str(exc))
                return False
            with open(run_file, 'r') as stdin_file, \
                 open(output_file, 'w') as stdout_file:
                
                # Use Popen to capture and mirror output to terminal
                process = subprocess.Popen(
                    [resolved_avl_path],
                    stdin=stdin_file,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, # Merge stderr into stdout
                    text=True,
                    cwd=self.work_dir
                )

                # Stream output to terminal and file
                while True:
                    line = process.stdout.readline()
                    if not line:
                        break
                    # Filter junk like progress dots if needed, otherwise print all
                    logger.info(f"[AVL] {line.strip()}")
                    stdout_file.write(line)
                    stdout_file.flush()

                process.wait(timeout=30)
                
            if process.returncode != 0:
                logger.debug(f"AVL returned code {process.returncode}")
                return False
            
            return True
            
        except FileNotFoundError:
            logger.error(f"AVL executable not found: '{self.avl_path}'")
            return False
            
        except subprocess.TimeoutExpired:
            logger.error("AVL execution timed out (>30 seconds)")
            return False

    def _parse_results(self, stdout_file: Path) -> Optional[Dict[str, float]]:
        """
        Parse AVL STDOUT stream output file.
        """
        if not stdout_file.exists():
            logger.error(f"Output file not found: {stdout_file}")
            return None
            
        alphas, cls, cds, cms = [], [], [], []
        current_alpha, current_cl, current_cd, current_cm = None, None, None, None
        fortran_error_line = None
        
        try:
            with open(stdout_file, 'r') as f:
                for line in f:
                    if "Fortran runtime error" in line and fortran_error_line is None:
                        fortran_error_line = line.strip()
                    if "Alpha =" in line:
                        if current_alpha is not None and current_cl is not None and current_cd is not None:
                            alphas.append(current_alpha)
                            cls.append(current_cl)
                            cds.append(current_cd)
                            cms.append(current_cm if current_cm is not None else 0.0)
                        
                        parts = line.split("Alpha =")[1].split()
                        current_alpha = float(parts[0])
                        current_cl, current_cd, current_cm = None, None, None
                        
                    elif "Cmtot =" in line:
                        parts = line.split("Cmtot =")[1].split()
                        current_cm = float(parts[0])
                    elif "CLtot =" in line:
                        parts = line.split("CLtot =")[1].split()
                        current_cl = float(parts[0])
                    elif "CDtot =" in line:
                        parts = line.split("CDtot =")[1].split()
                        current_cd = float(parts[0])
                        
            # Catch last one
            if current_alpha is not None and current_cl is not None and current_cd is not None:
                alphas.append(current_alpha)
                cls.append(current_cl)
                cds.append(current_cd)
                cms.append(current_cm if current_cm is not None else 0.0)
                
            if not cls:
                if fortran_error_line is not None:
                    logger.error("AVL Fortran runtime error: %s", fortran_error_line)
                logger.error("Failed to parse AVL forces.")
                return None
                
            cl_max = max(cls)
            cl_max_idx = cls.index(cl_max)
            alpha_stall = alphas[cl_max_idx]
            l_d = [cl / cd if cd > 0 else 0 for cl, cd in zip(cls, cds)]
            l_d_max = max(l_d)
            cl0 = cls[alphas.index(0.0)] if 0.0 in alphas else 0.0
            
            return {
                'CLmax': cl_max,
                'L_D_max': l_d_max,
                'alpha_stall': alpha_stall,
                'CL0': cl0,
                'Cm_cruise': cms[0] if cms else 0.0,
                'polar': {
                    'alpha': alphas,
                    'cl': cls,
                    'cd': cds,
                    'cm': cms
                }
            }
        except Exception as e:
            logger.error(f"Error parsing AVL stdout stream: {e}")
            return None

    def _cleanup(self, files: list):
        """Remove temporary files."""
        for f in files:
            if isinstance(f, Path) and f.exists():
                try:
                    os.remove(f)
                except Exception as e:
                    logger.debug(f"Could not remove {f}: {e}")
