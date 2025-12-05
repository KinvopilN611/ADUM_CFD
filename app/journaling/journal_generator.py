import math
from pathlib import Path

def generate_vs_journal(case_path, min_vel, max_vel, n_vel, angle, iterations, area, length, output_dir, journal_dir):
    """Generates a Fluent journal for Velocity Sweep."""
    case_path = Path(case_path)
    case_name = case_path.stem
    if case_name.endswith('.cas'):
        case_name = case_name[:-4]
    output_dir = Path(output_dir)
    journal_dir = Path(journal_dir)
    
    journal_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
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
    lines.append("(exit)") # Ensure exit

    journal_path.write_text("\n".join(lines))
    return journal_path

def generate_aoa_journal(case_path, min_aoa, max_aoa, n_angles, velocity, iterations, area, length, output_dir, journal_dir):
    """Generates a Fluent journal for AoA Sweep."""
    case_path = Path(case_path)
    case_name = case_path.stem
    if case_name.endswith('.cas'):
        case_name = case_name[:-4]
    output_dir = Path(output_dir)
    journal_dir = Path(journal_dir)
    
    journal_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    journal_path = journal_dir / f"{case_name}_aoa_sweep.jou"

    if n_angles > 1:
        step = (max_aoa - min_aoa) / (n_angles - 1)
        aoa_values = [min_aoa + i * step for i in range(n_angles)]
    else:
        aoa_values = [min_aoa]

    lines = [
        "; ===============================================================",
        f"; AoA Sweep Journal for case: {case_name}",
        "; ===============================================================",
        f'(ti-menu-load-string "file/read-case {case_path.as_posix()}")',
        '(ti-menu-load-string "report/reference-values/compute/velocity-inlet inlet")',
        "; ---- Initial report definitions ----",
        '(ti-menu-load-string "solve/report-definitions/add cl lift force-vector 0 0 1 thread-names fluid:1 wing")',
        '(ti-menu-load-string "solve/report-plots add cl active yes report-defs cl")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cl_conv active yes report-defs cl stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5")',
        '(ti-menu-load-string "solve/report-definitions/add cd drag force-vector 1 0 0 thread-names fluid:1 wing")',
        '(ti-menu-load-string "solve/report-plots add cd active yes report-defs cd")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cd_conv active yes report-defs cd stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5")',
        '(ti-menu-load-string "solve/monitors/residual convergence-criteria 0.0001 0.0001 0.0001 0.0001 0.0001 0.0001")',
        ""
    ]

    for aoa in aoa_values:
        rad = math.radians(aoa)
        vx = velocity * math.cos(rad)
        vz = velocity * math.sin(rad)
        report_cos = math.cos(rad)
        report_sin = math.sin(rad)

        label = f"aoa_{int(round(aoa))}".replace("+", "")

        cd_file = output_dir / f"cd_{case_name}_{label}.frp"
        cl_file = output_dir / f"cl_{case_name}_{label}.frp"
        yplus_file = output_dir / f"yplus_{case_name}_{label}.frp"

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
            ]

        # Common commands for all AoA
        lines += [
            f'(ti-menu-load-string "solve/report-definitions/edit cd force-vector {report_cos:.3f} 0 {report_sin:.3f}")',
            f'(ti-menu-load-string "solve/report-definitions/edit cl force-vector {-report_sin:.3f} 0 {report_cos:.3f}")',
            f'(ti-menu-load-string "report/reference-values density 1.225")',
            f'(ti-menu-load-string "report/reference-values velocity {velocity}")',
            f'(ti-menu-load-string "report/reference-values area  {area}")',
            f'(ti-menu-load-string "report/reference-values length {length}")',
            f'(ti-menu-load-string "solve/initialize hyb-initialization")',
            f'(ti-menu-load-string "solve/iterate {iterations}")',
            f'(ti-menu-load-string "report/forces/wall-forces yes {report_cos:.3f} 0 {report_sin:.3f} yes {cd_file.as_posix()}")',
            f'(ti-menu-load-string "report/forces/wall-forces yes {-report_sin:.3f} 0 {report_cos:.3f} yes {cl_file.as_posix()}")',
            f'(ti-menu-load-string "report/surface-integrals area-weighted-avg fluid:1 wing y-plus yes {yplus_file.as_posix()}")',
            ""
        ]

    lines.append(f'(ti-menu-load-string "file/write-data {(case_path.parent / case_name).as_posix()}")')
    lines.append("(exit)")

    journal_path.write_text("\n".join(lines))
    return journal_path
