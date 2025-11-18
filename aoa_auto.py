import math

def generate_aoa_journal(min_aoa, max_aoa, n_angles, velocity=20.0):
    # Create AoA list
    aoa_values = [min_aoa + i * (max_aoa - min_aoa) / (n_angles - 1) for i in range(n_angles)]

    journal_lines = []
    journal_lines.append("; ===============================================================")
    journal_lines.append("; Automatically Generated AoA Sweep Journal")
    journal_lines.append("; ===============================================================\n")

    for aoa in aoa_values:
        rad = math.radians(aoa)
        vx = velocity * math.cos(rad)
        vz = velocity * math.sin(rad)
        case_name = f"results_aoa_{aoa:+.0f}".replace("+", "")
        
        journal_lines.append(f"; ----------------- AoA = {aoa:.1f}° -----------------")
        journal_lines.append(f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet inlet no yes yes no 0 yes no {vx:.2f} no 0 no {vz:.2f} no no yes 5 10")')
        journal_lines.append('(ti-menu-load-string "solve/initialize/initialize-flow")')
        journal_lines.append('(ti-menu-load-string "solve/iterate 30")')
        #journal_lines.append(f'(ti-menu-load-string "/file/write-case-data {case_name}.cas")')
        journal_lines.append(f'(ti-menu-load-string "report/forces/wall-forces yes 1 0 0 yes D:\ADUM\Aoa\Aoa_500k\data_500k\cd_{case_name}.frp")\n')
        journal_lines.append(f'(ti-menu-load-string "report/forces/wall-forces yes 0 0 1 yes D:\ADUM\Aoa\Aoa_500k\data_500k\cl_{case_name}.frp")\n')



    return "\n".join(journal_lines)

if __name__ == "__main__":
    print("=== Fluent AoA Sweep Journal Generator ===")
    min_aoa = float(input("Enter minimum angle of attack (deg): "))
    max_aoa = float(input("Enter maximum angle of attack (deg): "))
    n_angles = int(input("Enter number of angles to simulate: "))

    journal = generate_aoa_journal(min_aoa, max_aoa, n_angles)
    filename = "aoa_sweep_auto.jou"
    with open(filename, "w") as f:
        f.write(journal)

    print(f"\nJournal file '{filename}' generated successfully!")
    print("You can now run it in Fluent with:")
    print(f"    fluent 3d -i {filename}")
