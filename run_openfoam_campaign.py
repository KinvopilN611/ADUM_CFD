import os
import sys
from openfoam_runner.runner import OpenFOAMRunner

def main():
    # Configuration
    # Adjust these paths as needed
    BASE_WORK_DIR = r"C:\Users\Uporabnik\Documents\ADUM\openFOAM\Runs"
    STL_PATH = r"\\wsl.localhost\Ubuntu\home\lipovnik_adum\wingCase\constant\triSurface\wing.stl"
    # AoA Sweep Parameters
    AOA_LIST = [0, 2, 4, 6, 8, 10, 12, 14, 16] # Degrees
    VELOCITY = 20.0 # m/s
    
    # Ensure work directory exists
    if not os.path.exists(BASE_WORK_DIR):
        os.makedirs(BASE_WORK_DIR)
        
    print(f"Starting OpenFOAM Campaign in {BASE_WORK_DIR}")
    print(f"Wing STL: {STL_PATH}")
    print(f"AoAs: {AOA_LIST}")
    print(f"Velocity: {VELOCITY} m/s")
    
    runner = OpenFOAMRunner(BASE_WORK_DIR, STL_PATH, velocity_mag=VELOCITY)
    
    results = runner.run_sweep(AOA_LIST)
    
    print("\nCampaign Finished.")
    print("Results Summary:")
    print("AoA\tCl\tCd\tCm")
    print("-" * 30)
    for aoa, res in results.items():
        if res:
            print(f"{aoa}\t{res['Cl']:.4f}\t{res['Cd']:.4f}\t{res['Cm']:.4f}")
        else:
            print(f"{aoa}\tFAILED")
            
    # Optionally save results to CSV
    import csv
    with open(os.path.join(BASE_WORK_DIR, "results.csv"), "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["AoA", "Cl", "Cd", "Cm", "Time"])
        for aoa, res in results.items():
            if res:
                writer.writerow([aoa, res['Cl'], res['Cd'], res['Cm'], res['ResultTime']])

if __name__ == "__main__":
    main()
