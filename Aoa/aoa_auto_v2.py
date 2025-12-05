import math
from pathlib import Path

# ========================== CONFIG ==========================
OUTPUT_DIR = Path(r"D:\ADUM\Aoa\Aoa_500k\data_500k")
JOURNAL_DIR = Path(r"D:\ADUM\Aoa\Aoa_500k")
ITERATIONS = 30
# ============================================================

def generate_aoa_journal(case_path, min_aoa, max_aoa, n_angles, velocity=20.0):
    case_path = Path(case_path)
    case_name = case_path.stem
    journal_path = JOURNAL_DIR / f"{case_name}_aoa_sweep.jou"

    # Create AoA list
    aoa_values = [min_aoa + i * (max_aoa - min_aoa) / (n_angles - 1) for i in range(n_angles)]

    lines = [
        "; ===============================================================",
        f"; AoA Sweep Journal for case: {case_name}",
        "; ===============================================================",
        f'(ti-menu-load-string "file/read-case {case_path.as_posix()}")',
        '(ti-menu-load-string "report/reference-values/compute/velocity-inlet inlet")',
        "; ---- Initial report definitions ----",
        '(ti-menu-load-string "solve/report-definitions/add cl lift force-vector 0 0 1 thread-names solid:1 wing")',
        '(ti-menu-load-string "solve/report-plots add cl active yes report-defs cl")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cl_conv active yes report-defs cl stop-criterion 0.0001")',
        '(ti-menu-load-string "solve/report-definitions/add cd drag force-vector 1 0 0 thread-names solid:1 wing")',
        '(ti-menu-load-string "solve/report-plots add cd active yes report-defs cd")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cd_conv active yes report-defs cd stop-criterion 0.0001")',
        ""
    ]

    for aoa in aoa_values:
        rad = math.radians(aoa)
        vx = velocity * math.cos(rad)
        vz = velocity * math.sin(rad)
        report_cos = math.cos(rad)
        report_sin = math.sin(rad)

        label = f"aoa_{int(round(aoa))}".replace("+", "")
        cd_file = OUTPUT_DIR / f"cd_{case_name}_{label}.frp"
        cl_file = OUTPUT_DIR / f"cl_{case_name}_{label}.frp"

        # AoA‑dependent boundary condition switching
        if aoa > 5:
            lines += [
                f"; ---- AoA = {aoa:.1f} deg ----",
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z- velocity-inlet")',
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall velocity-inlet")',
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z_ pressure-outlet")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet inlet no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z- no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/pressure-outlet wall_z_ yes no 0 no yes no no yes 5 10 yes no no no")',
                f'(ti-menu-load-string "solve/report-definitions/edit cd force-vector {report_cos:.3f} 0 {report_sin:.3f}")',
                f'(ti-menu-load-string "solve/report-definitions/edit cl force-vector {-report_sin:.3f} 0 {report_cos:.3f}")',
                f'(ti-menu-load-string "report/reference-values density 1.225")',
                f'(ti-menu-load-string "report/reference-values velocity 20.0")',
                f'(ti-menu-load-string "report/reference-values area  0.3889")',
                f'(ti-menu-load-string "report/reference-values length 0.4")',
                f'(ti-menu-load-string "solve/initialize hyb-initialization")',
                f'(ti-menu-load-string "solve/iterate {ITERATIONS}")',
                f'(ti-menu-load-string "report/forces/wall-forces yes {report_cos:.3f} 0 {report_sin:.3f} yes {cd_file.as_posix()}")',
                f'(ti-menu-load-string "report/forces/wall-forces yes {-report_sin:.3f} 0 {report_cos:.3f} yes {cl_file.as_posix()}")',
                ""
        ]
        elif aoa < -5:
                lines += [
                    f"; ---- AoA = {aoa:.1f} deg ----",
                    f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z_ velocity-inlet")',
                    f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z- pressure-outlet")',
                    f'(ti-menu-load-string "define/boundary-conditions/zone-type wall velocity-inlet")',
                    f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet inlet no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                    f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z_ no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                    f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                    f'(ti-menu-load-string "define/boundary-conditions/pressure-outlet wall_z- yes no 0 no yes no no yes 5 10 yes no no no")',
                    f'(ti-menu-load-string "solve/report-definitions/edit cd force-vector {report_cos:.3f} 0 {report_sin:.3f}")',
                    f'(ti-menu-load-string "solve/report-definitions/edit cl force-vector {-report_sin:.3f} 0 {report_cos:.3f}")',
                    f'(ti-menu-load-string "report/reference-values density 1.225")',
                    f'(ti-menu-load-string "report/reference-values velocity 20.0")',
                    f'(ti-menu-load-string "report/reference-values area  0.3889")',
                    f'(ti-menu-load-string "report/reference-values length 0.4")',
                    f'(ti-menu-load-string "solve/initialize hyb-initialization")',
                    f'(ti-menu-load-string "solve/iterate {ITERATIONS}")',
                    f'(ti-menu-load-string "report/forces/wall-forces yes {report_cos:.3f} 0 {report_sin:.3f} yes {cd_file.as_posix()}")',
                    f'(ti-menu-load-string "report/forces/wall-forces yes {-report_sin:.3f} 0 {report_cos:.3f} yes {cl_file.as_posix()}")',
                    ""
                ]
        else:
            lines += [
                f"; ---- AoA = {aoa:.1f} deg ----",
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z- velocity-inlet")',
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z_ velocity-inlet")',
                f'(ti-menu-load-string "define/boundary-conditions/zone-type wall velocity-inlet")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet inlet no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z_ no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z- no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
                f'(ti-menu-load-string "solve/report-definitions/edit cd force-vector {report_cos:.3f} 0 {report_sin:.3f}")',
                f'(ti-menu-load-string "solve/report-definitions/edit cl force-vector {-report_sin:.3f} 0 {report_cos:.3f}")',
                f'(ti-menu-load-string "report/reference-values density 1.225")',
                f'(ti-menu-load-string "report/reference-values velocity 20.0")',
                f'(ti-menu-load-string "report/reference-values area  0.3889")',
                f'(ti-menu-load-string "report/reference-values length 0.4")',
                f'(ti-menu-load-string "solve/initialize hyb-initialization")',
                f'(ti-menu-load-string "solve/iterate {ITERATIONS}")',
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
    print("=== Fluent AoA Sweep Journal Generator ===")
    case_file = input("Enter path to base case file (.cas): ").strip()
    min_aoa = float(input("Enter minimum angle of attack (deg): "))
    max_aoa = float(input("Enter maximum angle of attack (deg): "))
    n_angles = int(input("Enter number of angles to simulate: "))

    journal = generate_aoa_journal(case_file, min_aoa, max_aoa, n_angles)
    print(f"\nJournal file '{journal}' generated successfully!")
    print("You can now run it in Fluent with:")
    print(f"    fluent 3ddp -i {journal}")
