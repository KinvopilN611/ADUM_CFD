import math
from pathlib import Path

 HEAD
def generate_vs_journal(case_path, min_vel, max_vel, n_vel, angle, iterations, area, length, output_dir, journal_dir, thread_name_1, thread_name_2, thread_name_3, thread_name_4):

def generate_vs_journal(case_path, min_vel, max_vel, n_vel, angle, iterations, area, length, output_dir, journal_dir):
 165b3bb337f7b527ffe7eff311f52b5f37ab6252
    """Generates a Fluent journal for Velocity Sweep."""
    case_path = Path(case_path)
    case_name = case_path.stem
    if case_name.endswith('.cas'):
        case_name = case_name[:-4]
    output_dir = Path(output_dir)
    journal_dir = Path(journal_dir)
    
    journal_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
 HEAD

    thread_1 = thread_name_1
    thread_2 = thread_name_2
    thread_3 = thread_name_3
    thread_4 = thread_name_4

 165b3bb337f7b527ffe7eff311f52b5f37ab6252
    
    journal_path = journal_dir / f"{case_name}_vs.jou"

    # Create Velocity list
    if n_vel > 1:
        vs_values = [min_vel + i * (max_vel - min_vel) / (n_vel - 1) for i in range(n_vel)]
    else:
        vs_values = [min_vel]

    lines = [
        "; ",
        f"; Velocity Sweep Journal for case: {case_name}",
        "; ",
        f'(ti-menu-load-string "file/read-case {case_path.as_posix()}")',
 HEAD
        f'(ti-menu-load-string "solve/report-definitions/add cl lift force-vector 0 0 1 thread-names {thread_1} {thread_2} {thread_3} {thread_4}")',
        '(ti-menu-load-string "solve/report-plots add cl active yes report-defs cl")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cl_conv active yes report-defs cl stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5 print yes")',
        f'(ti-menu-load-string "solve/report-definitions/add cd drag force-vector 1 0 0 thread-names {thread_1} {thread_2} {thread_3} {thread_4}")',
        '(ti-menu-load-string "solve/report-plots add cd active yes report-defs cd")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cd_conv active yes report-defs cd stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5 print yes")',

        '(ti-menu-load-string "solve/report-definitions/add cl lift force-vector 0 0 1 thread-names wing fluid:1")',
        '(ti-menu-load-string "solve/report-plots add cl active yes report-defs cl")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cl_conv active yes report-defs cl stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5")',
        '(ti-menu-load-string "solve/report-definitions/add cd drag force-vector 1 0 0 thread-names wing fluid:1")',
        '(ti-menu-load-string "solve/report-plots add cd active yes report-defs cd")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cd_conv active yes report-defs cd stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5")',
 165b3bb337f7b527ffe7eff311f52b5f37ab6252
        '(ti-menu-load-string "solve/monitors/residual convergence-criteria 0.0001 0.0001 0.0001 0.0001 0.0001 0.0001")',
        ""
    ]

    for velocity in vs_values:
        rad = math.radians(angle)
        vx = velocity * math.cos(rad)
        vz = velocity * math.sin(rad)
        report_cos = math.cos(rad)
        report_sin = math.sin(rad)

 HEAD
        # Use float formatting to avoid collisions and precision loss
        # vs_10.5 
        label = f"vs_{velocity:.4g}".replace(".", "_").replace("+", "")
        # Remove trailing _ if mainly integer? No, keep it consistent.
        # But data_extractor expects numbers. 
        # extract regex: vs[_=]*(-?\d+\.?\d*)
        # If I output "vs_10_5", regex matches "10", stops at "_".
        # This breaks float parsing.
        
        # Better: Keep the dot if possible, or handle underscore as decimal in extractor.
        # Extractor regex: (-?\d+\.?\d*) -> expects dot.
        # So I must use dot in filename.
        label = f"vs_{velocity:.4f}".replace("+", "") # Keep dot
        

        label = f"vs_{int(round(velocity))}".replace("+", "")
 165b3bb337f7b527ffe7eff311f52b5f37ab6252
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

    lines.append(f'(ti-menu-load-string "file/write-data {case_path.as_posix()}")')
    lines.append("(exit)") # Ensure exit

    journal_path.write_text("\n".join(lines))
    return journal_path

 HEAD
def generate_aoa_journal(case_path, min_aoa, max_aoa, n_angles, velocity, iterations, area, length, output_dir, journal_dir, thread_name_1, thread_name_2, thread_name_3, thread_name_4, 
                         surface_1="slice_1", plane_dist_1=0.1, surface_2="slice_2", plane_dist_2=0.5, surface_3="slice_3", plane_dist_3=0.9, paths_to_skip=5, enable_visualization=True):

def generate_aoa_journal(case_path, min_aoa, max_aoa, n_angles, velocity, iterations, area, length, output_dir, journal_dir):
 165b3bb337f7b527ffe7eff311f52b5f37ab6252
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

 HEAD
    thread_1 = thread_name_1
    thread_2 = thread_name_2
    thread_3 = thread_name_3
    thread_4 = thread_name_4


 165b3bb337f7b527ffe7eff311f52b5f37ab6252
    if n_angles > 1:
        step = (max_aoa - min_aoa) / (n_angles - 1)
        aoa_values = [min_aoa + i * step for i in range(n_angles)]
    else:
        aoa_values = [min_aoa]

    lines = [
        "; ",
        f"; AoA Sweep Journal for case: {case_name}",
        "; ",
        f'(ti-menu-load-string "file/read-case {case_path.as_posix()}")',
        '(ti-menu-load-string "report/reference-values/compute/velocity-inlet inlet")',
        "; ---- Initial report definitions ----",
 HEAD
        f'(ti-menu-load-string "solve/report-definitions/add cl lift force-vector 0 0 1 thread-names {thread_1} {thread_2} {thread_3} {thread_4}")',
        '(ti-menu-load-string "solve/report-plots add cl active yes report-defs cl")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cl_conv active yes report-defs cl stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5 print yes")',
        f'(ti-menu-load-string "solve/report-definitions/add cd drag force-vector 1 0 0 thread-names {thread_1} {thread_2} {thread_3} {thread_4}")',
        '(ti-menu-load-string "solve/report-plots add cd active yes report-defs cd")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cd_conv active yes report-defs cd stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5 print yes")',
        '(ti-menu-load-string "solve/monitors/residual convergence-criteria 0.0001 0.0001 0.0001 0.0001 0.0001 0.0001")',
        "",

    ]
    
    if enable_visualization:
        lines += [
            "; ---- Surface Creation ----",
            f'(ti-menu-load-string "display/surface/plane-surface {surface_1} zx-plane {plane_dist_1}")',
            f'(ti-menu-load-string "display/surface/plane-surface {surface_2} zx-plane {plane_dist_2}")',
            f'(ti-menu-load-string "display/surface/plane-surface {surface_3} zx-plane {plane_dist_3}")',
            ""
        ]

        '(ti-menu-load-string "solve/report-definitions/add cl lift force-vector 0 0 1 thread-names fluid:1 wing")',
        '(ti-menu-load-string "solve/report-plots add cl active yes report-defs cl")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cl_conv active yes report-defs cl stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5")',
        '(ti-menu-load-string "solve/report-definitions/add cd drag force-vector 1 0 0 thread-names fluid:1 wing")',
        '(ti-menu-load-string "solve/report-plots add cd active yes report-defs cd")',
        '(ti-menu-load-string "solve/convergence-conditions/conv-reports add cd_conv active yes report-defs cd stop-criterion 0.0001 initial-values-to-ignore 50 previous-values-to-consider 5")',
        '(ti-menu-load-string "solve/monitors/residual convergence-criteria 0.0001 0.0001 0.0001 0.0001 0.0001 0.0001")',
        ""
    ]
 165b3bb337f7b527ffe7eff311f52b5f37ab6252

    for aoa in aoa_values:
        rad = math.radians(aoa)
        vx = velocity * math.cos(rad)
        vz = velocity * math.sin(rad)
        report_cos = math.cos(rad)
        report_sin = math.sin(rad)

 HEAD
        aoa_save = aoa+10

        photo_correction_cos = 1.4 - 1.4 * math.cos(rad)
        photo_correction_sin = 1.4 * math.sin(rad)

        # label = f"aoa_{int(round(aoa))}".replace("+", "")
        # Use float precision
        label = f"aoa_{aoa:.2f}".replace("+", "")

        label = f"aoa_{int(round(aoa))}".replace("+", "")
 165b3bb337f7b527ffe7eff311f52b5f37ab6252

        cd_file = output_dir / f"cd_{case_name}_{label}.frp"
        cl_file = output_dir / f"cl_{case_name}_{label}.frp"
        yplus_file = output_dir / f"yplus_{case_name}_{label}.frp"

 HEAD
        lines += [
            f"; ---- AoA = {aoa:.1f} deg ----",
            f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z- velocity-inlet")',
            f'(ti-menu-load-string "define/boundary-conditions/zone-type wall_z_ velocity-inlet")',
            f'(ti-menu-load-string "define/boundary-conditions/zone-type wall velocity-inlet")',
            f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet inlet no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
            f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
            f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z_ no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',
            f'(ti-menu-load-string "define/boundary-conditions/velocity-inlet wall_z- no yes yes no 0 yes no {vx:.4f} no 0 no {vz:.4f} no no yes 5 10")',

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
 165b3bb337f7b527ffe7eff311f52b5f37ab6252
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
            ""
        ]

 HEAD
        if enable_visualization:
            lines += [
                "; ---- Visualization & Save Picture ----",
                f'(ti-menu-load-string "display/objects/create contour {surface_1}_{aoa} surfaces-list {surface_1} () coloring smooth field pressure q")',
                f'(ti-menu-load-string "display/objects/create pathlines {surface_1}_{aoa}_p surfaces-list {surface_1} () color-map color gray q skip {paths_to_skip} range clip-to-range max-value 0 min-value 0 q step 50 q")',
                f'(ti-menu-load-string "display/objects/display {surface_1}_{aoa}_p")',
                f'(ti-menu-load-string "display/objects/add-to-graphics {surface_1}_{aoa}")',
                f'(ti-menu-load-string "display/views default-view")',
                f'(ti-menu-load-string "display/views/camera pan-camera 0 -45 roll-camera -135 dolly -150.1692352294922 -119.1105041503906 0 zoom 40 dolly 1.4 0 0 roll {aoa} dolly {photo_correction_cos} {photo_correction_sin} 0")',
                f'(ti-menu-load-string "display/save-picture {(output_dir / f"conturs_{surface_1}_{aoa_save}").as_posix()}")',
                "",
                f'(ti-menu-load-string "display/objects/create contour {surface_2}_{aoa} surfaces-list {surface_2} () coloring smooth field pressure q")',
                f'(ti-menu-load-string "display/objects/create pathlines {surface_2}_{aoa}_p surfaces-list {surface_2} () color-map color gray q skip {paths_to_skip} range clip-to-range max-value 0 min-value 0 q step 50 q")',
                f'(ti-menu-load-string "display/objects/display {surface_2}_{aoa}_p")',
                f'(ti-menu-load-string "display/objects/add-to-graphics {surface_2}_{aoa}")',
                f'(ti-menu-load-string "display/views default-view")',
                f'(ti-menu-load-string "display/views/camera pan-camera 0 -45 roll-camera -135 dolly -150.1692352294922 -119.1105041503906 0 zoom 40 dolly 1.4 0 0 roll {aoa} dolly {photo_correction_cos} {photo_correction_sin} 0")',
                f'(ti-menu-load-string "display/save-picture {(output_dir / f"conturs_{surface_2}_{aoa_save}").as_posix()}")',
                "",
                f'(ti-menu-load-string "display/objects/create contour {surface_3}_{aoa} surfaces-list {surface_3} () coloring smooth field pressure q")',
                f'(ti-menu-load-string "display/objects/create pathlines {surface_3}_{aoa}_p surfaces-list {surface_3} () color-map color gray q skip {paths_to_skip} range clip-to-range max-value 0 min-value 0 q step 50 q")',
                f'(ti-menu-load-string "display/objects/display {surface_3}_{aoa}_p")',
                f'(ti-menu-load-string "display/objects/add-to-graphics {surface_3}_{aoa}")',
                f'(ti-menu-load-string "display/views default-view")',
                f'(ti-menu-load-string "display/views/camera pan-camera 0 -45 roll-camera -135 dolly -150.1692352294922 -119.1105041503906 0 zoom 40 dolly 1.4 0 0 roll {aoa} dolly {photo_correction_cos} {photo_correction_sin} 0")',
                f'(ti-menu-load-string "display/save-picture {(output_dir / f"conturs_{surface_3}_{aoa_save}").as_posix()}")',
                ""
            ]


 165b3bb337f7b527ffe7eff311f52b5f37ab6252
    lines.append(f'(ti-menu-load-string "file/write-data {(case_path.parent / case_name).as_posix()}")')
    lines.append("(exit)")

    journal_path.write_text("\n".join(lines))
    return journal_path
