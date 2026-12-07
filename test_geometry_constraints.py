import sys
import os
import numpy as np

# Add project root and modules to sys.path
root_dir = r"d:\ADUM_2\ADUM\Code"
sys.path.append(root_dir)
sys.path.append(os.path.join(root_dir, 'modules'))

from xflr5_integration.parametric_wing import ParametricWing, CSTAirfoil
from parametric_CAD.geometry_validation import GeometryValidator

def test_validator():
    validator = GeometryValidator()
    
    def create_wing(S=0.3, AR=10, taper=0.45, tc_root=0.14, tc_tip=0.11):
        wing = ParametricWing()
        span = np.sqrt(AR * S)
        mean_chord = S / span
        root_chord = (2.0 * mean_chord) / (1.0 + taper)
        tip_chord = root_chord * taper
        
        wing.span = span
        wing.root_chord = root_chord
        wing.tip_chord = tip_chord
        wing.sweep_LE = 5.0
        wing.dihedral = 3.0
        wing.twist_root = 0.0
        wing.twist_tip = -2.0
        
        # Mock root airfoil
        # For CST, max thickness is roughly 1.0 - 1.2 * max(au - al)
        # To get specific t/c, let's just scale coefficients.
        # au_root = [0.2, 0.2, 0.2, 0.2, 0.2, 0.2] for ~15% thick
        # We'll use a special test airfoil from_coordinates for better control if needed, 
        # but scaling current simple au/al works for testing the validator call.
        
        def mock_cst(target_tc):
             # The max of C(x) = x^0.5 * (1-x)^1.0 is ~0.385
             # Roughly, thickness = 0.385 * (au_i - al_i) if all coeffs are same
             w_total = target_tc / 0.385
             au = np.ones(6) * (w_total * 0.7)
             al = np.ones(6) * (w_total * -0.3)
             return CSTAirfoil(au, al)

        wing.airfoil_root = mock_cst(tc_root)
        wing.airfoil_tip = mock_cst(tc_tip)
        
        return wing

    print("--- Testing Wing Geometry Validation ---")

    # 1. Valid Wing
    wing = create_wing(AR=10, taper=0.45)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"Valid Wing: {valid}, {msg} (AR=10, taper=0.45, croot/b={wing.root_chord/wing.span:.3f}, ctip={wing.tip_chord:.3f}m)")

    # 2. Low AR (Short)
    wing = create_wing(AR=6.0, taper=0.45)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"Low AR Wing: {valid}, {msg}")

    # 3. High AR (Slender)
    wing = create_wing(AR=14.0, taper=0.45)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"High AR Wing: {valid}, {msg}")

    # 4. Low Taper (Needle tip)
    wing = create_wing(AR=10, taper=0.3)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"Low Taper Wing: {valid}, {msg}")

    # 5. Stubbly Wing (High croot/b)
    # At fixed S=0.3, lower AR and lower taper increase croot/b
    # Formula: croot/b = 2 / (AR * (1 + lambda))
    # If AR=7, lambda=0.35: croot/b = 2 / (7 * 1.35) = 0.211 (Passes near limit)
    # If AR=6, lambda=0.4: croot/b = 2 / (6 * 1.4) = 0.238 (Fails ratio)
    wing = create_wing(AR=6.5, taper=0.4)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"Stubbly Wing (AR=6.5, taper=0.4): {valid}, {msg}")

    # 6. Slender Root (Low croot/b)
    # If AR=13, lambda=0.6: croot/b = 2 / (13 * 1.6) = 0.096 (Passes)
    # If AR=15, lambda=0.6: croot/b = 2 / (15 * 1.6) = 0.083 (Fails AR first)
    wing = create_wing(AR=12, taper=0.6)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"High AR, High Taper (Slender Root): {valid}, {msg} (croot/b={wing.root_chord/wing.span:.3f})")

    # 7. Absolute Tip Chord Minimum
    wing = create_wing(S=0.1, AR=12, taper=0.4)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"Small Wing (ctip < 0.08m): {valid}, {msg}")

    # 8. Root t/c too thin
    wing = create_wing(tc_root=0.10, tc_tip=0.10)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"Thin Root t/c (10%): {valid}, {msg}")

    # 9. Tip t/c too thick
    wing = create_wing(tc_root=0.15, tc_tip=0.14)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"Thick Tip t/c (14%): {valid}, {msg}")

    # 10. Tip t/c > Root t/c
    wing = create_wing(tc_root=0.13, tc_tip=0.14)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"Tip > Root t/c: {valid}, {msg}")

    # 11. Root Absolute Thickness Fail
    # tc_root = 0.13, root_chord = 0.15m -> tabs = 0.0195m (< 20mm)
    wing = create_wing(S=0.1, AR=10, taper=0.5, tc_root=0.13)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"Tabs Root < 20mm: {valid}, {msg} (abs={wing.airfoil_root.max_thickness()*wing.root_chord*1000:.1f}mm)")

    # 12. Tip Absolute Thickness Fail
    # tc_tip = 0.10, tip_chord = 0.07m -> tabs = 0.007m (< 8mm)
    wing = create_wing(S=0.1, AR=12, taper=0.6, tc_tip=0.10)
    valid, msg = validator.validate_wing_planform(wing)
    print(f"Tabs Tip < 8mm: {valid}, {msg} (abs={wing.airfoil_tip.max_thickness()*wing.tip_chord*1000:.1f}mm)")

if __name__ == "__main__":
    test_validator()
