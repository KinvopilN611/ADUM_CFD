import math
from pathlib import Path

import math
from pathlib import Path

# ========================== CONFIG ==========================
OUTPUT_DIR = Path(r"D:\ADUM\Aoa\Aoa_500k\data_500k")
JOURNAL_DIR = Path(r"D:\ADUM\Aoa\Aoa_500k")

# ============================================================

def generate_vs_journal(case_path, min_vel, max_vel, n_vel, angle, iterations, area, length, output_dir, journal_dir):
    case_path = Path(case_path)
    case_name = case_path.stem
    output_dir = Path(output_dir)
    journal_dir = Path(journal_dir)
    
    journal_path = journal_dir / f"{case_name}_vs.jou"

    # Create Velocity list
    if n_vel > 1:
        vs_values = [min_vel + i * (max_vel - min_vel) / (n_vel - 1) for i in range(n_vel)]
    else:
        vs_values = [min_vel]

    lines = [
        "; ===============================================================",
        f"; Velocity Sweep Journal for case: {case_name}",
        "; ===============================================================",
        f'(ti-menu-load-string "file/read-case {case_path.as_posix()}")',
        '(ti-menu-load-string "solve/report-definitions/add cl lift force-vector 0 0 1 thread-names wing fluid:1")',
        '(ti-menu-load-string "solve/report-plots add cl active yes report-defs cl")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cl_conv active yes report-defs cl stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5")',
        '(ti-menu-load-string "solve/report-definitions/add cd drag force-vector 1 0 0 thread-names wing fluid:1")',
        '(ti-menu-load-string "solve/report-plots add cd active yes report-defs cd")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cd_conv active yes report-defs cd stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5")',
        '(ti-menu-load-string "solve/monitors/residual convergence-criteria 0.0001 0.0001 0.0001 0.0001 0.0001 0.0001")',
        ""
    ]

    for velocity in vs_values:
        rad = math.radians(angle)
        vx = velocity * math.cos(rad)
        vz = velocity * math.sin(rad)
        report_cos = math.cos(rad)
        report_sin = math.sin(rad)

        label = f"vs_{int(round(velocity))}".replace("+", "")
        cd_file = output_dir / f"cd_{case_name}_{label}.frp"
        cl_file = output_dir / f"cl_{case_name}_{label}.frp"

        # Common velocity inlet setup
        lines += [
            f'(ti-menu-load-string "solve/report-definitions/edit cd force-vector {report_cos:.3f} 0 {report_sin:.3f}")',
            f'(ti-menu-load-string "solve/report-definitions/edit cl force-vector {-report_sin:.3f} 0 {report_cos:.3f}")',
            f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet inlet no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
            f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z_ no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
            f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z- no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
            f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
            f'(ti-menu-load-string "report/reference-values density 1.225")',
            f'(ti-menu-load-string "report/reference-values velocity {velocity}")',
            f'(ti-menu-load-string "report/reference-values area {area}")',
            f'(ti-menu-load-string "report/reference-values length {length}")',
            f'(ti-menu-load-string "solve/initialize hyb-initialization")',
            f'(ti-menu-load-string "solve/iterate {iterations}")',
            f'(ti-menu-load-string "report/forces/wall-forces yes {report_cos:.3f} 0 {report_sin:.3f} yes {cd_file.as_posix()}")',
            f'(ti-menu-load-string "report/forces/wall-forces yes {-report_sin:.3f} 0 {report_cos:.3f} yes {cl_file.as_posix()}")',
            ""
        ]

    lines.append(f'(ti-menu-load-string "file/write-case-data {case_path.as_posix()}")')
    lines.append("(exit)")

    journal_path.write_text("\n".join(lines))
    print(f"Created journal: {journal_path.name}")
    return journal_path


if __name__ == "__main__":
    print("=== Fluent Velocity Sweep Journal Generator ===")
    case_file = input("Enter path to base case file (.cas): ").strip()
    min_velocity = float(input("Enter minimum velocity (m/s): "))
    max_velocity = float(input("Enter maximum velocity (m/s): "))
    n_velocities = int(input("Enter number of velocities to simulate: "))
    angle = float(input("Enter angle of attack (deg): "))
    iterations = int(input("Enter number of iterations: "))
    area = float(input("Enter reference area (m^2): "))
    length = float(input("Enter reference length (m): "))
    out_dir = input("Enter output directory: ")
    jou_dir = input("Enter journal directory: ")

    journal = generate_vs_journal(case_file, min_velocity, max_velocity, n_velocities, angle, iterations, area, length, out_dir, jou_dir)
    print(f"\nJournal file '{journal}' generated successfully!")
    print("You can now run it in Fluent with:")
    print(f"    fluent 3ddp -i {journal}")
