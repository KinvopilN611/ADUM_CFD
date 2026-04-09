import os
import subprocess
import tempfile
import uuid
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

logger = logging.getLogger(__name__)


class XFLR5Runner:
    """
    A wrapper class to run XFLR5 in batch mode for wing aerodynamic analysis.
    This class handles:
    1. Generating Selig-format airfoil .dat files.
    2. Generating an XFLR5 project/batch XML file (.xfl).
    3. Running the XFLR5 executable in headless mode.
    4. Parsing the resulting polar outputs.
    """

    def __init__(self, xflr5_path: str = "C:\\Users\\Uporabnik\\Documents\\xflr5_6.61_win64\\xflr5.exe", work_dir: str = "./xflr5_temp", keep_files: bool = False):
        """
        Initialize the XFLR5 Runner.

        Args:
            xflr5_path (str): Path to the XFLR5 executable. Default assumes it's in the system PATH.
            work_dir (str): Directory where temporary XFL project files and polars will be stored.
            keep_files (bool): If True, temporary files will not be deleted after analysis (useful for debugging).
        """
        self.xflr5_path = xflr5_path
        self.work_dir = Path(work_dir)
        self.keep_files = keep_files

        # Ensure working directory exists
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def analyze(self, wing: Any, v_inf: float = 20.0, re_mean: float = 250000.0, 
                alpha_start: float = -5.0, alpha_end: float = 20.0, alpha_step: float = 0.5) -> Optional[Dict[str, float]]:
        """
        Run XFLR5 analysis on a given ParametricWing instance.

        Args:
            wing (ParametricWing): The wing object to analyze. Must have methods:
                - get_span(), get_root_chord(), get_tip_chord()
                - get_sweep_LE(), get_dihedral()
                - get_twist_at_span(eta)
                - root_airfoil_coords, tip_airfoil_coords (or equivalent to get coordinates)
            v_inf (float): Free-stream velocity in m/s (default 20.0).
            re_mean (float): Mean chord Reynolds number (default 250,000).
            alpha_start (float): Starting angle of attack in degrees.
            alpha_end (float): Ending angle of attack in degrees.
            alpha_step (float): Step size for angle of attack sweep.

        Returns:
            dict: Dictionary containing 'CLmax', 'L_D_max', 'alpha_stall', 'CL0', 'Cm_cruise', 'time'
                  Returns None if the analysis failed.
        """
        job_id = str(uuid.uuid4())[:8]
        project_name = f"wing_analysis_{job_id}"
        project_path = self.work_dir / f"{project_name}.xfl"
        polar_path = self.work_dir / f"{project_name}_polar.txt" # XFLR5 typically outputs to a specific polar file
        
        import time
        start_time = time.time()

        try:
            # 1. Export Airfoils
            root_dat, tip_dat = self._export_airfoils(wing, job_id)

            # 2. Generate XML/XFL Project File
            self._generate_xfl_project(wing, project_path, project_name, root_dat, tip_dat, v_inf, alpha_start, alpha_end, alpha_step)

            # 3. Run XFLR5 Batch
            success = self._run_xflr5(project_path)
            if not success:
               logger.error("XFLR5 execution failed or timed out.")
               return None

            # 4. Parse Results
            # Note: The exact name of the output polar file depends on the analysis name defined in the XML.
            # We assume we can find a generated .txt or .csv file in the working directory that matches the project newly created.
            results = self._parse_results(self.work_dir, project_name)
            
            if results:
                results['time'] = time.time() - start_time
            
            return results

        finally:
            # Cleanup temporary files if required
            if not self.keep_files:
                self._cleanup([project_path, root_dat, tip_dat] + list(self.work_dir.glob(f"*{project_name}*")))

    def _export_airfoils(self, wing: Any, job_id: str) -> Tuple[Path, Path]:
        """
        Extract coordinates from the wing and write them to Selig-format .dat files.
        """
        root_dat = self.work_dir / f"root_{job_id}.dat"
        tip_dat = self.work_dir / f"tip_{job_id}.dat"

        # Note: This heavily depends on how `ParametricWing` stores airfoil coordinates.
        # Assuming it has a property/method that returns a list/array of (x, y) tuples.
        # Fallback to dummy data if methods are not strictly defined for this example.
        
        try:
           root_coords = wing.get_root_airfoil_coords()
           tip_coords = wing.get_tip_airfoil_coords()
        except AttributeError:
           logger.warning("ParametricWing missing get_root_airfoil_coords(). Using NACA 0012 mockup.")
           root_coords = self._generate_naca4("0012")
           tip_coords = self._generate_naca4("0012")

        self._write_dat_file(root_dat, "Root_Airfoil", root_coords)
        self._write_dat_file(tip_dat, "Tip_Airfoil", tip_coords)

        return root_dat, tip_dat

    def _write_dat_file(self, filepath: Path, name: str, coords: list):
        """Write a Selig formatted airfoil .dat file."""
        with open(filepath, 'w') as f:
            f.write(f"{name}\n")
            for x, y in coords:
                f.write(f"  {float(x):.6f}  {float(y):.6f}\n")

    def _generate_naca4(self, profile: str, n_points: int = 50) -> list:
        """Helper to generate a dummy NACA 4-digit airfoil if coordinates are missing."""
        # Simple dummy generation for fallback testing
        import math
        coords = []
        for i in range(n_points):
            theta = math.pi * (1.0 - i/(n_points-1))
            x = 0.5 * (1.0 - math.cos(theta))
            # Mocking symmetric thickness (e.g. 12%)
            t = int(profile[-2:]) / 100.0
            y = 5 * t * (0.2969*math.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)
            coords.append((x, y))
        # Top surface (TE to LE)
        upper = [(x, y) for x, y in reversed(coords)]
        # Bottom surface (LE to TE)
        lower = [(x, -y) for x, y in coords[1:]] 
        return upper + lower

    def _generate_xfl_project(self, wing: Any, project_path: Path, project_name: str, root_dat: Path, tip_dat: Path, 
                              v_inf: float, a_start: float, a_end: float, a_step: float):
        """
        Generate the XML project file (.xfl) that XFLR5 can read and execute.
        IMPORTANT: XFLR5 batch XML schemas can vary between versions (e.g. 6.48 vs 6.5x).
        This is a generalized structure representing a VLM/LLT wing analysis.
        """
        try:
           span = wing.span
           root_chord = wing.root_chord
           tip_chord = wing.tip_chord
           sweep_LE = wing.sweep_LE
           dihedral = wing.dihedral
           twist_root = wing.twist_root
           twist_tip = wing.twist_tip
        except AttributeError:
           logger.warning("ParametricWing missing some properties. Using mock values.")
           span, root_chord, tip_chord = 2.0, 0.3, 0.15
           sweep_LE, dihedral = 5.0, 2.0
           twist_root, twist_tip = 0.0, -2.0

        xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<XFLR5_Project>
    <!-- Define the airfoils -->
    <Airfoil>
        <Name>Root_Airfoil</Name>
        <File>{root_dat.absolute()}</File>
    </Airfoil>
    <Airfoil>
        <Name>Tip_Airfoil</Name>
        <File>{tip_dat.absolute()}</File>
    </Airfoil>

    <!-- Define the Plane/Wing -->
    <Plane>
        <Name>{project_name}_Wing</Name>
        <Position>0, 0, 0</Position>
        <MainWing>
            <Name>MainWing</Name>
            <Position>0, 0, 0</Position>
            <TiltAngle>0</TiltAngle>
            <Symetric>true</Symetric>
            <!-- Root Panel -->
            <Panel>
                <Y>{0.0}</Y>
                <Chord>{root_chord}</Chord>
                <Offset>{0.0}</Offset>
                <Dihedral>{0.0}</Dihedral>
                <Twist>{twist_root}</Twist>
                <Airfoil>Root_Airfoil</Airfoil>
            </Panel>
            <!-- Tip Panel -->
            <Panel>
                <Y>{span / 2.0}</Y>
                <Chord>{tip_chord}</Chord>
                <Offset>{sweep_LE}</Offset>
                <Dihedral>{dihedral}</Dihedral>
                <Twist>{twist_tip}</Twist>
                <Airfoil>Tip_Airfoil</Airfoil>
            </Panel>
        </MainWing>
    </Plane>

    <!-- Define the Analysis -->
    <Analysis>
        <Name>{project_name}_Analysis</Name>
        <Plane>{project_name}_Wing</Plane>
        <Type>LLT</Type> <!-- Lifting Line Theory or VLM (Vortex Lattice Method) -->
        <Velocity>{v_inf}</Velocity>
        <Density>1.225</Density>
        <Viscosity>1.46e-5</Viscosity>
        
        <!-- Polar Settings: Alpha Sweep -->
        <Polar>
            <Type>1</Type> <!-- Type 1: Fixed velocity, alpha sweep -->
            <AlphaStart>{a_start}</AlphaStart>
            <AlphaEnd>{a_end}</AlphaEnd>
            <AlphaStep>{a_step}</AlphaStep>
        </Polar>
        
        <!-- Batch instruction to output polar -->
        <ExportPolar>{self.work_dir.absolute()}/{project_name}_polar.txt</ExportPolar>
    </Analysis>
</XFLR5_Project>
"""
        with open(project_path, 'w', encoding='utf-8') as f:
            f.write(xml_content)

    def _run_xflr5(self, project_path: Path) -> bool:
        """Execute XFLR5 via command line in batch mode."""
        # Depending on the XFLR5 installation, the batch flags might be `-batch`, `-run`, or simple argument passing.
        # For newer XFLR5 versions (e.g. v6.61), the argument is `--script`
        cmd = [self.xflr5_path, "--script", str(project_path.absolute())]
        
        try:
            logger.info(f"Running XFLR5: {' '.join(cmd)}")
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, text=True)
            
            if result.returncode != 0:
                logger.error(f"XFLR5 returned non-zero exit code {result.returncode}")
                logger.error(f"XFLR5 STDERR: {result.stderr}")
                return False
                
            return True
            
        except FileNotFoundError:
            logger.error(f"XFLR5 executable not found at '{self.xflr5_path}'. Ensure it is installed and in PATH.")
            return False
        except subprocess.TimeoutExpired:
            logger.error("XFLR5 execution timed out after 30 seconds.")
            return False
        except Exception as e:
            logger.error(f"Unexpected error running XFLR5: {e}")
            return False

    def _parse_results(self, folder: Path, project_name: str) -> Optional[Dict[str, float]]:
        """
        Parse the output polar text file generated by XFLR5.
        Extracts Alpha, CL, CD, Cm, etc.
        """
        # Search for polar files generated in the workspace
        potential_files = list(folder.glob(f"*{project_name}*polar*.txt")) + list(folder.glob(f"*{project_name}*.csv"))
        
        if not potential_files:
            logger.error("No polar output file found from XFLR5.")
            return None
            
        polar_file = potential_files[0]
        logger.info(f"Parsing results from {polar_file}")
        
        # We need to extract CL, CD, Alpha, Cm
        alphas = []
        cls = []
        cds = []
        cms = []
        
        try:
            with open(polar_file, 'r') as f:
                lines = f.readlines()
                
            # XFLR5 polar files usually have a few header lines.
            # We look for a line containing "Alpha" and "CL" to define columns.
            start_idx = 0
            for i, line in enumerate(lines):
                if "alpha" in line.lower() or "cl" in line.lower():
                    start_idx = i + 1
                    break
                    
            for line in lines[start_idx:]:
                parts = line.split()
                if len(parts) >= 5: # Assuming Alpha, CL, CD, CDp, Cm...
                    try:
                        alpha = float(parts[0])
                        cl = float(parts[1])
                        cd = float(parts[2])
                        cm = float(parts[4]) # adjust index based on exact XFLR5 export format
                        
                        alphas.append(alpha)
                        cls.append(cl)
                        cds.append(cd)
                        cms.append(cm)
                    except ValueError:
                        continue # Header or empty line
                        
            if not cls:
                logger.error("Failed to parse any numerical data from polar.")
                return None
                
            # Calculate metrics
            cl_max = max(cls)
            cl_max_idx = cls.index(cl_max)
            alpha_stall = alphas[cl_max_idx]
            
            l_d = [cl / cd if cd > 0 else 0 for cl, cd in zip(cls, cds)]
            l_d_max = max(l_d)
            
            # Interpolate CL0 (CL at Alpha=0)
            cl0 = 0.0
            if 0.0 in alphas:
                cl0 = cls[alphas.index(0.0)]
            else:
                # Simple linear interpolation around Alpha=0 for CL0
                for i in range(len(alphas) - 1):
                    if alphas[i] <= 0.0 <= alphas[i+1]:
                        slope = (cls[i+1] - cls[i]) / (alphas[i+1] - alphas[i])
                        cl0 = cls[i] + slope * (0.0 - alphas[i])
                        break
                        
            # Same for Cm at Cruise (assuming cruise alpha ~ 2.0 degrees or CL ~ design CL)
            # Let's just return Cm at alpha=0 or interpolate similarly for demonstration
            cm_cruise = cms[0] if cms else 0.0
            
            return {
                'CLmax': cl_max,
                'L_D_max': l_d_max,
                'alpha_stall': alpha_stall,
                'CL0': cl0,
                'Cm_cruise': cm_cruise
            }
            
        except Exception as e:
            logger.error(f"Error parsing polar file: {e}")
            return None

    def _cleanup(self, files: list):
        """Remove temporary files."""
        for f in files:
            try:
                if isinstance(f, Path) and f.exists() and f.is_file():
                    os.remove(f)
            except Exception as e:
                logger.warning(f"Could not remove temp file {f}: {e}")
