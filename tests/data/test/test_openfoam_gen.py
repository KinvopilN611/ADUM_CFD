import os
import shutil
import unittest
import math
import sys

# Add Code directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from openfoam_runner.case_generator import CaseGenerator
from openfoam_runner.extractor import Extractor

class TestOpenFOAMGen(unittest.TestCase):
    def setUp(self):
        self.test_dir = os.path.join(os.path.dirname(__file__), "temp_case_test")
        self.stl_path = os.path.join(os.path.dirname(__file__), "dummy.stl")
        
        # Create dummy STL
        with open(self.stl_path, "w") as f:
            f.write("solid dummy\nendsolid dummy")
            
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
            
    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        if os.path.exists(self.stl_path):
            os.remove(self.stl_path)

    def test_generation_and_vectors(self):
        try:
            generator = CaseGenerator(self.test_dir, self.stl_path)
            # AoA = 45 degrees, Vel = 100
            # Vx = 100 * cos(45) ~= 70.71
            # Vy = 100 * sin(45) ~= 70.71
            generator.generate_case(aoa=45.0, velocity_mag=100.0)
            
            self.assertTrue(os.path.exists(os.path.join(self.test_dir, "system", "controlDict")))
            self.assertTrue(os.path.exists(os.path.join(self.test_dir, "constant", "triSurface", "wing.stl")))
            
            # Check controlDict for forceCoeffs
            with open(os.path.join(self.test_dir, "system", "controlDict"), "r") as f:
                content = f.read()
                self.assertIn("#includeFunc forceCoeffs", content)
                
            # Check U for velocity vectors
            with open(os.path.join(self.test_dir, "0", "U"), "r") as f:
                content = f.read()
                # We look for "uniform (70.71"
                self.assertIn("uniform (70.71", content)
        except Exception as e:
            import traceback
            with open("error.log", "w") as f:
                f.write(traceback.format_exc())
            raise e
            
    def test_extraction(self):
        try:
            # Mock directory structure
            pp_dir = os.path.join(self.test_dir, "postProcessing", "forceCoeffs", "0")
            os.makedirs(pp_dir)
            
            dat_content = """# Time Cm Cd Cl Cl(f) Cl(r)
100 0.1 0.2 0.3 0.15 0.15
200 -0.05 0.04 0.8 0.4 0.4
"""
            with open(os.path.join(pp_dir, "forceCoeffs.dat"), "w") as f:
                f.write(dat_content)
                
            extractor = Extractor(self.test_dir)
            res = extractor.get_force_coeffs()
            
            self.assertIsNotNone(res)
            self.assertAlmostEqual(res['Time'], 200.0)
            self.assertAlmostEqual(res['Cl'], 0.8)
            self.assertAlmostEqual(res['Cd'], 0.04)
        except Exception as e:
            import traceback
            with open("error.log", "w") as f:
                f.write(traceback.format_exc())
            raise e

if __name__ == '__main__':
    unittest.main()
