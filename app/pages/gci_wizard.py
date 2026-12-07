import os
import json
import asyncio
import inspect
from pathlib import Path
from nicegui import ui, app, run
import numpy as np
import math
import trimesh

# Project imports
from modules.openfoam_runner.runner import OpenFOAMRunner
from modules.openfoam_runner.cluster_runner import ClusterConfig, ClusterRunner
from modules.openfoam_runner.case_generator import MeshConfig, MeshGenerator, CaseGenerator
from modules.openfoam_runner.extractor import Extractor
from analysis.richardson import calculate_richardson, generate_gci_report

STATE_FILE = "gci_wizard_state.json"

def compute_area_and_mac(stl_path, span_axis=1, chord_axis=0, n_sections=40):
    """
    span_axis, chord_axis: 0=X, 1=Y, 2=Z — prilagodi glede na konvencijo geometrije
    """
    mesh = trimesh.load(stl_path)

    bounds = mesh.bounds  # (2, 3): [min, max] po X/Y/Z
    y_min, y_max = bounds[0, span_axis], bounds[1, span_axis]

    # majhen inset od robov, da se izogneš degeneriranim rezinam na konicah
    y_stations = np.linspace(y_min + 1e-4, y_max - 1e-4, n_sections)

    chords, valid_y = [], []

    for y in y_stations:
        plane_normal = np.zeros(3)
        plane_normal[span_axis] = 1.0
        plane_origin = np.zeros(3)
        plane_origin[span_axis] = y

        section = mesh.section(plane_origin=plane_origin, plane_normal=plane_normal)
        if section is None:
            continue  # postaja izven geometrije

        pts = section.vertices
        local_chord = pts[:, chord_axis].max() - pts[:, chord_axis].min()

        chords.append(local_chord)
        valid_y.append(y)

    chords = np.array(chords)
    valid_y = np.array(valid_y)

    S = np.trapezoid(chords, valid_y)
    MAC = np.trapezoid(chords**2, valid_y) / S

    return S, MAC, valid_y, chords

class GCIState:
    def __init__(self):
        self.stl_path = ""
        self.velocity = 50.0
        self.ref_area = 0.5
        self.ref_length = 0.2
        self.eval_aoa = 5.0
        
        # Grid triad configuration
        self.config_mode = "ratio"  # 'ratio' or 'explicit'
        self.max_cells = 6_000_000
        self.refinement_ratio = 1.30
        
        # Explicit cell counts (N1 = Fine, N2 = Medium, N3 = Coarse)
        self.n_fine = 6_000_000
        self.n_medium = 2_730_000
        self.n_coarse = 1_240_000
        self.cell_tolerance = 0.05
        
        # Cluster
        self.n_cores = 16
        self.node_list = "hpc-core-15"
        self.cluster_hostname = "hpc-core.um.si"
        self.cluster_username = "adum"
        self.cluster_password = ""
        
        self.is_running = False
        self.results = None
        self.job_status = "idle"
        
        self.load()

    def update_derived_cells(self):
        if self.config_mode == "ratio":
            self.n_fine = int(self.max_cells)
            r3 = self.refinement_ratio ** 3
            self.n_medium = max(100_000, int(self.n_fine / r3))
            self.n_coarse = max(50_000, int(self.n_medium / r3))

    def save(self):
        with open(STATE_FILE, "w") as f:
            json.dump({
                "stl_path": self.stl_path,
                "velocity": self.velocity,
                "ref_area": self.ref_area,
                "ref_length": self.ref_length,
                "mac": self.ref_length,
                "eval_aoa": self.eval_aoa,
                "config_mode": self.config_mode,
                "max_cells": self.max_cells,
                "refinement_ratio": self.refinement_ratio,
                "n_fine": self.n_fine,
                "n_medium": self.n_medium,
                "n_coarse": self.n_coarse,
                "cell_tolerance": self.cell_tolerance,
                "n_cores": self.n_cores,
                "node_list": self.node_list,
                "cluster_hostname": self.cluster_hostname,
                "cluster_username": self.cluster_username,
                "cluster_password": self.cluster_password,
                "is_running": self.is_running,
                "job_status": self.job_status,
                "results": self.results
            }, f)

    def load(self):
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r") as f:
                    data = json.load(f)
                    self.stl_path = data.get("stl_path", "")
                    self.velocity = data.get("velocity", 50.0)
                    self.ref_area = data.get("ref_area", 0.5)
                    self.ref_length = data.get("ref_length", data.get("mac", 0.2))

                    if self.stl_path and os.path.exists(self.stl_path):
                        try:
                            S, MAC, _, _ = compute_area_and_mac(self.stl_path)
                            self.ref_length = float(data.get("ref_length", data.get("mac", MAC)))
                            if data.get("mac") is None or not np.isfinite(self.ref_length):
                                self.ref_length = float(MAC)
                                self.ref_area = float(S)
                            elif abs(float(self.ref_length) - float(MAC)) > 1e-6:
                                self.ref_length = float(MAC)
                                self.ref_area = float(S)
                            else:
                                self.ref_area = float(data.get("ref_area", S))
                            ui.notify(f"Loaded geometry-derived reference values: area={self.ref_area:.3f} m², length={self.ref_length:.3f} m.")
                        except Exception as geo_err:
                            print(f"Geometry-derived reference values unavailable: {geo_err}")
                            self.ref_area = float(data.get("ref_area", 0.5))
                            self.ref_length = float(data.get("ref_length", data.get("mac", 0.2)))
                    else:
                        self.ref_area = float(data.get("ref_area", 0.5))
                        self.ref_length = float(data.get("ref_length", data.get("mac", 0.2)))

                    self.eval_aoa = data.get("eval_aoa", 5.0)
                    self.config_mode = data.get("config_mode", "ratio")
                    self.max_cells = data.get("max_cells", 6_000_000)
                    self.refinement_ratio = data.get("refinement_ratio", 1.30)
                    self.n_fine = data.get("n_fine", 6_000_000)
                    self.n_medium = data.get("n_medium", 2_730_000)
                    self.n_coarse = data.get("n_coarse", 1_240_000)
                    self.cell_tolerance = data.get("cell_tolerance", 0.05)
                    self.n_cores = data.get("n_cores", 16)
                    self.node_list = data.get("node_list", "hpc-core-15")
                    self.cluster_hostname = data.get("cluster_hostname", "hpc-core.um.si")
                    self.cluster_username = data.get("cluster_username", "adum")
                    self.cluster_password = data.get("cluster_password", "")
                    self.is_running = data.get("is_running", False)
                    self.job_status = data.get("job_status", "idle")
                    self.results = data.get("results", None)
            except Exception as e:
                print(f"Failed to load GCI state: {e}")

def render():
    state = GCIState()
    state.update_derived_cells()
    
    if state.is_running:
        ui.notify("Recovered active GCI calculation from previous session.")

    def refresh_geometry_scene(scene_obj):
        if scene_obj is None:
            return
        with scene_obj:
            scene_obj.clear()
            if state.stl_path and os.path.exists(state.stl_path):
                try:
                    stl_url = app.add_static_file(local_file=state.stl_path)
                    scene_obj.stl(stl_url).material('#8b5cf6')
                    try:
                        mesh = trimesh.load(state.stl_path)
                        max_dim = float(max(mesh.extents)) if hasattr(mesh, 'extents') else 2.0
                        cx, cy, cz = (float(v) for v in mesh.centroid) if hasattr(mesh, 'centroid') else (0.0, 0.0, 0.0)
                        cam_dist = max(3.0, max_dim * 1.6)
                        scene_obj.move_camera(
                            x=cx,
                            y=cy - cam_dist,
                            z=cz + cam_dist * 0.7,
                            look_at_x=cx,
                            look_at_y=cy,
                            look_at_z=cz,
                            duration=0.2
                        )
                    except Exception as cam_err:
                        print(f"Failed to auto-frame STL camera: {cam_err}")
                except Exception as e:
                    print(f"Failed to load STL in 3D scene: {e}")
            else:
                scene_obj.sphere().material('#ff8800').move(2, 2)
                scene_obj.cylinder(1, 0.5, 2, 20).material('#ff8888', opacity=0.5).move(-2, 1)
                scene_obj.extrusion([[0, 0], [0, 1], [1, 0.5]], 0.1).material('#884444').move(2, -1)
            scene_obj.axes_helper()

    def run_gci_task(triad_cells):
        """
        Executes adaptive meshing and flow solve for Fine, Medium, and Coarse grids.
        triad_cells = [n_fine, n_medium, n_coarse]
        """
        base_work_dir = os.path.abspath(os.path.join(os.getcwd(), "results", "gci_study"))
        os.makedirs(base_work_dir, exist_ok=True)
        
        target_node = None if state.node_list in ("Any", "Auto-assign", "", None) else state.node_list
        cfg = ClusterConfig(
            n_cores=state.n_cores,
            hostname=state.cluster_hostname,
            username=state.cluster_username,
            ssh_password=state.cluster_password if state.cluster_password else None,
            node_list=target_node
        )
        cr = ClusterRunner(cfg)
        
        sweep_name = os.path.basename(base_work_dir)
        remote_sweep_dir = f"{cfg.remote_base_dir}/{sweep_name}"
        
        grid_names = ["fine", "medium", "coarse"]
        grid_results = {}
        
        for name, target_cell_count in zip(grid_names, triad_cells):
            grid_base_dir = os.path.join(base_work_dir, f"grid_{name}")
            remote_base_dir = f"{remote_sweep_dir}/grid_{name}"
            
            # Step 1: Meshing with target cell count via adaptive bisection
            mesher = MeshGenerator(grid_base_dir, state.stl_path, mesh_config=MeshConfig())
            mesh_res = mesher.generate_mesh_with_target_cells(
                mesh_settings={},
                target_cells=int(target_cell_count),
                tolerance=float(state.cell_tolerance),
                n_cores=cfg.n_cores,
                cluster_runner=cr,
                remote_base_dir=remote_base_dir
            )
            actual_cells = mesh_res.get("final_cell_count", target_cell_count)
            
            # Step 2: Solve case for evaluation AoA
            case_name = f"case_aoa_{state.eval_aoa:.1f}"
            local_case_dir = os.path.join(grid_base_dir, case_name)
            remote_case_dir = f"{remote_base_dir}/{case_name}"
            
            generator = CaseGenerator(grid_base_dir, local_case_dir)
            generator.generate_case(
                aoa=state.eval_aoa,
                velocity_mag=state.velocity,
                ref_area=state.ref_area,
                ref_length=state.ref_length,
                n_cores=cfg.n_cores
            )
            
            cr.run_case_remote(local_case_dir, remote_case_dir, cfg.n_cores, state.eval_aoa)
            
            # Step 3: Extract results
            extractor = Extractor(local_case_dir)
            coeffs = extractor.get_force_coeffs() or {}
            
            grid_results[name] = {
                "target_cells": target_cell_count,
                "actual_cells": actual_cells,
                "cl": float(coeffs.get("Cl", coeffs.get("cl", coeffs.get("CL", 0.0)))),
                "cd": float(coeffs.get("Cd", coeffs.get("cd", coeffs.get("CD", 0.0)))),
                "cm": float(coeffs.get("Cm", coeffs.get("cm", coeffs.get("CM", 0.0)))),
            }
            
        # Perform Richardson Extrapolation
        n1 = grid_results["fine"]["actual_cells"]
        n2 = grid_results["medium"]["actual_cells"]
        n3 = grid_results["coarse"]["actual_cells"]
        
        cl1 = grid_results["fine"]["cl"]
        cl2 = grid_results["medium"]["cl"]
        cl3 = grid_results["coarse"]["cl"]
        
        cd1 = grid_results["fine"]["cd"]
        cd2 = grid_results["medium"]["cd"]
        cd3 = grid_results["coarse"]["cd"]
        
        richardson_cl = calculate_richardson([n1], [cl1], [n2], [cl2], [n3], [cl3], dimension=3)
        richardson_cd = calculate_richardson([n1], [cd1], [n2], [cd2], [n3], [cd3], dimension=3)
        
        final_summary = {
            "grids": grid_results,
            "aoa": state.eval_aoa,
            "richardson_cl": {
                "p": float(richardson_cl["p"][0]),
                "extrapolated": float(richardson_cl["extrapolated"][0]),
                "gci_fine": float(richardson_cl["gci_fine"][0]),
                "gci_medium": float(richardson_cl["gci_medium"][0]),
                "r21": float(richardson_cl["r21"][0]),
                "r32": float(richardson_cl["r32"][0]),
                "asymptotic_ratio": float(richardson_cl["asymptotic_ratio"][0]),
                "convergence_type": str(richardson_cl["convergence_type"][0])
            },
            "richardson_cd": {
                "p": float(richardson_cd["p"][0]),
                "extrapolated": float(richardson_cd["extrapolated"][0]),
                "gci_fine": float(richardson_cd["gci_fine"][0]),
                "gci_medium": float(richardson_cd["gci_medium"][0]),
                "r21": float(richardson_cd["r21"][0]),
                "r32": float(richardson_cd["r32"][0]),
                "asymptotic_ratio": float(richardson_cd["asymptotic_ratio"][0]),
                "convergence_type": str(richardson_cd["convergence_type"][0])
            }
        }
        return final_summary

    async def start_gci_study(stepper):
        if not state.stl_path or not os.path.exists(state.stl_path):
            ui.notify("Please upload or select an STL geometry file.", type='negative')
            return
            
        stepper.next()
        state.is_running = True
        state.job_status = "running"
        state.results = None
        state.save()
        
        status_label.set_text("Dispatching 3-grid GCI study to cluster (Meshing & Solving 3 grids)...")
        spinner.visible = True
        
        triad = [state.n_fine, state.n_medium, state.n_coarse]
        results = await run.io_bound(run_gci_task, triad)
        
        state.is_running = False
        state.job_status = "completed" if results else "failed"
        state.results = results
        state.save()

        try:
            spinner.visible = False
            if results:
                status_label.set_text("GCI Calculation Completed Successfully!")
                draw_gci_results(results)
            else:
                status_label.set_text("GCI study failed on cluster. Check logs.")
        except Exception as ui_err:
            print(f"UI update skipped (client disconnected/reloaded): {ui_err}")

    async def handle_upload(e):
        try:
            os.makedirs("data", exist_ok=True)
            fname = getattr(e, "name", None)
            if not fname and hasattr(e, "file"):
                fname = getattr(e.file, "filename", getattr(e.file, "name", "uploaded_gci.stl"))
            if not fname:
                fname = "uploaded_gci.stl"
                
            file_path = os.path.join("data", fname)
            content = None
            if hasattr(e, "content"):
                read_res = e.content.read()
                content = await read_res if inspect.isawaitable(read_res) else read_res
            elif hasattr(e, "file") and hasattr(e.file, "read"):
                read_res = e.file.read()
                content = await read_res if inspect.isawaitable(read_res) else read_res
            elif hasattr(e, "read"):
                read_res = e.read()
                content = await read_res if inspect.isawaitable(read_res) else read_res
            else:
                content = b""
                
            if content is None:
                content = b""

            with open(file_path, "wb") as f:
                f.write(content)
                
            state.stl_path = os.path.abspath(file_path)
            state.save()
            ui.notify(f"Successfully uploaded {fname}", type='positive', position='top')
            stl_label.set_text(f"Selected: {fname}")

            S, MAC, valid_y, chords = compute_area_and_mac(file_path)
            state.ref_length = float(MAC)
            state.ref_area = float(S)
            state.save()
            if ref_area_input is not None:
                ref_area_input.set_value(state.ref_area)
            if ref_length_input is not None:
                ref_length_input.set_value(state.ref_length)
            if geometry_scene is not None:
                refresh_geometry_scene(geometry_scene)
            ui.notify(f"Calculated MAC ({MAC:.3f}) and reference area ({S:.3f}) from geometry.")
        except Exception as exc:
            import traceback
            traceback.print_exc()
            ui.notify(f"Upload error: {exc}", type='negative', position='top')

    async def query_cluster_nodes():
        node_status_container.clear()
        with node_status_container:
            ui.spinner('dots', size='sm', color='teal')
            ui.label('Querying HPC nodes via SSH...').classes('text-sm text-gray-500')
        
        def fetch_nodes():
            cfg = ClusterConfig(
                hostname=state.cluster_hostname,
                username=state.cluster_username,
                ssh_password=state.cluster_password if state.cluster_password else None
            )
            runner = ClusterRunner(cfg)
            return runner.get_node_status()

        nodes = await run.io_bound(fetch_nodes)
        node_status_container.clear()
        
        with node_status_container:
            if not nodes:
                ui.label('Unable to retrieve node list. Verify SSH connection credentials.').classes('text-sm text-red-500 font-medium')
                return

            columns = [
                {'name': 'node', 'label': 'Node', 'field': 'node', 'align': 'left'},
                {'name': 'state', 'label': 'State', 'field': 'state', 'align': 'center'},
                {'name': 'cpus', 'label': 'CPUs (Alloc/Idle/Total)', 'field': 'cpus', 'align': 'center'},
                {'name': 'partition', 'label': 'Partition', 'field': 'partition', 'align': 'left'},
            ]
            ui.table(columns=columns, rows=nodes, row_key='node').classes('w-full mt-2')

    def draw_gci_results(results):
        if not results:
            return

        try:
            results_container.clear()
            with results_container:
                ui.label('Grid Convergence Index (GCI) Report').classes('text-2xl font-bold mb-4 text-purple-900')

                grids = results["grids"]
                cl_res = results["richardson_cl"]
                cd_res = results["richardson_cd"]

                # Metrics cards
                with ui.row().classes('w-full gap-4 mb-6'):
                    with ui.card().classes('flex-1 bg-purple-50 p-4 border border-purple-200 rounded-lg shadow-sm'):
                        ui.label('Order of Convergence (p)').classes('text-xs text-purple-700 font-bold uppercase')
                        ui.label(f"CL: {cl_res['p']:.2f} | CD: {cd_res['p']:.2f}").classes('text-2xl font-black text-purple-900')
                        ui.label(f"Type: {cl_res['convergence_type']}").classes('text-xs text-gray-500')
                    with ui.card().classes('flex-1 bg-blue-50 p-4 border border-blue-200 rounded-lg shadow-sm'):
                        ui.label('Fine Grid Uncertainty (GCI)').classes('text-xs text-blue-700 font-bold uppercase')
                        ui.label(f"CL: ±{cl_res['gci_fine']:.2f}% | CD: ±{cd_res['gci_fine']:.2f}%").classes('text-2xl font-black text-blue-900')
                        ui.label(f"Medium: ±{cl_res['gci_medium']:.2f}%").classes('text-xs text-gray-500')
                    with ui.card().classes('flex-1 bg-emerald-50 p-4 border border-emerald-200 rounded-lg shadow-sm'):
                        ui.label('Richardson Extrapolated (h → 0)').classes('text-xs text-emerald-700 font-bold uppercase')
                        ui.label(f"CL: {cl_res['extrapolated']:.4f} | CD: {cd_res['extrapolated']:.4f}").classes('text-2xl font-black text-emerald-900')
                        ui.label(f"Fine: CL {grids['fine']['cl']:.4f}, CD {grids['fine']['cd']:.4f}").classes('text-xs text-gray-500')
                    with ui.card().classes('flex-1 bg-amber-50 p-4 border border-amber-200 rounded-lg shadow-sm'):
                        ui.label('Asymptotic Range Check').classes('text-xs text-amber-700 font-bold uppercase')
                        ui.label(f"{cl_res['asymptotic_ratio']:.3f}").classes('text-2xl font-black text-amber-900')
                        ui.label("Target: ~1.00 (in asymptotic range)" if 0.95 <= cl_res['asymptotic_ratio'] <= 1.05 else "Deviation from asymptotic regime").classes('text-xs text-gray-500')
                # Table of 3 Grids
                grid_table_rows = [
                    {
                        'level': '1 (Fine)',
                        'cells': f"{grids['fine']['actual_cells']:,}",
                        'h_rel': '1.00',
                        'cl': f"{grids['fine']['cl']:.4f}",
                        'cd': f"{grids['fine']['cd']:.4f}",
                        'gci_cl': f"±{cl_res['gci_fine']:.2f}%",
                        'gci_cd': f"±{cl_res['gci_fine']:.2f}%"
                    },
                    {
                        'level': '2 (Medium)',
                        'cells': f"{grids['medium']['actual_cells']:,}",
                        'h_rel': f"{cl_res['r21']:.2f}",
                        'cl': f"{grids['medium']['cl']:.4f}",
                        'cd': f"{grids['medium']['cd']:.4f}",
                        'gci_cl': f"±{cl_res['gci_medium']:.2f}%",
                        'gci_cd': f"±{cl_res['gci_medium']:.2f}%"
                    },
                    {
                        'level': '3 (Coarse)',
                        'cells': f"{grids['coarse']['actual_cells']:,}",
                        'h_rel': f"{(cl_res['r21']*cl_res['r32']):.2f}",
                        'cl': f"{grids['coarse']['cl']:.4f}",
                        'cd': f"{grids['coarse']['cd']:.4f}",
                        'gci_cl': "-",
                        'gci_cd': "-"
                    },
                ]
                table_cols = [
                    {'name': 'level', 'label': 'Grid Level', 'field': 'level', 'align': 'left'},
                    {'name': 'cells', 'label': 'Actual Cells', 'field': 'cells', 'align': 'right'},
                    {'name': 'h_rel', 'label': 'Relative Spacing (h/h1)', 'field': 'h_rel', 'align': 'center'},
                    {'name': 'cl', 'label': 'CL', 'field': 'cl', 'align': 'right'},
                    {'name': 'cd', 'label': 'CD', 'field': 'cd', 'align': 'right'},
                    {'name': 'gci_cl', 'label': 'GCI (CL)', 'field': 'gci_cl', 'align': 'right'},
                    {'name': 'gci_cd', 'label': 'GCI (CD)', 'field': 'gci_cd', 'align': 'right'},
                ]
                ui.table(columns=table_cols, rows=grid_table_rows, row_key='level').classes('w-full mb-6')
                # Interactive Plotly Richardson Extrapolation Plot
                import plotly.graph_objects as go
                h_vals = [0.0, 1.0, cl_res['r21'], cl_res['r21'] * cl_res['r32']]
                cl_vals = [cl_res['extrapolated'], grids['fine']['cl'], grids['medium']['cl'], grids['coarse']['cl']]
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=h_vals, y=cl_vals,
                    mode='lines+markers',
                    name='CL vs h',
                    marker=dict(size=[12, 10, 10, 10], color=['gold', 'purple', 'purple', 'purple']),
                    error_y=dict(
                        type='data',
                        symmetric=True,
                        array=[0, grids['fine']['cl'] * (cl_res['gci_fine'] / 100.0), 0, 0],
                        visible=True
                    )
                ))
                fig.update_layout(
                    title=f"Richardson Extrapolation & GCI Uncertainty for AoA = {state.eval_aoa}°",
                    xaxis_title="Relative Grid Spacing h / h₁ (0 = Extrapolated Continuum)",
                    yaxis_title="Lift Coefficient (CL)",
                    template="plotly_white"
                )
                ui.plotly(fig).classes('w-full h-96')
        except Exception as e:
            print(f"Skipping draw_gci_results (UI element/client no longer active): {e}")

    geometry_scene = None
    ref_area_input = None
    ref_length_input = None

    # Main Card
    with ui.card().classes('w-full max-w-5xl mx-auto mt-8 shadow-xl rounded-xl p-0 overflow-hidden'):
        with ui.row().classes('w-full bg-purple-700 text-white p-6 items-center'):
            ui.icon('calculate', size='32px')
            ui.label('Grid Convergence Index (GCI) Calculator').classes('text-2xl font-bold ml-4 tracking-wide')
            
        with ui.stepper().props('vertical').classes('w-full p-4') as stepper:
            
            # Step 1: Geometry & Flow Conditions
            with ui.step('Geometry & Evaluation Conditions'):
                ui.label('Upload STL Geometry').classes('text-lg font-semibold text-gray-800 mb-2')
                with ui.card().classes('w-full bg-purple-50 border-2 border-dashed border-purple-300 shadow-none items-center p-6 mb-6'):
                    ui.upload(on_upload=handle_upload, auto_upload=True, max_files=1).props('flat color=purple')
                    stl_label = ui.label(f"Selected: {state.stl_path}" if state.stl_path else "No file selected").classes('text-sm text-gray-600 mt-2 font-medium')
                
                with ui.scene().classes('w-full h-64') as geometry_scene:
                    refresh_geometry_scene(geometry_scene)

                ui.label('Flow Conditions & Study Angle').classes('text-lg font-semibold text-gray-800 mb-4')
                with ui.row().classes('w-full gap-6'):
                    ui.number('Velocity (m/s)', value=state.velocity, format='%.1f', on_change=lambda e: setattr(state, 'velocity', e.value) or state.save()).props('outlined color=purple').classes('flex-1')
                    ui.number('Evaluation AoA (°)', value=state.eval_aoa, format='%.1f', on_change=lambda e: setattr(state, 'eval_aoa', e.value) or state.save()).props('outlined color=purple').classes('flex-1')
                    ref_area_input = ui.number('Ref Area (m²)', value=state.ref_area, format='%.3f', on_change=lambda e: setattr(state, 'ref_area', e.value) or state.save()).props('outlined color=purple').classes('flex-1')
                    ref_length_input = ui.number('Ref Length (m)', value=state.ref_length, format='%.3f', on_change=lambda e: setattr(state, 'ref_length', e.value) or state.save()).props('outlined color=purple').classes('flex-1')
                
                with ui.stepper_navigation().classes('mt-6'):
                    ui.button('Next Step', on_click=stepper.next).props('color=purple rounded')
                    
            # Step 2: Grid Triad Configuration
            with ui.step('Grid Triad Configuration (N₁, N₂, N₃)'):
                ui.label('Select Configuration Mode').classes('text-lg font-semibold text-gray-800 mb-2')
                
                def on_mode_change(e):
                    state.config_mode = e.value
                    state.update_derived_cells()
                    state.save()
                    ratio_container.set_visibility(e.value == 'ratio')
                    explicit_container.set_visibility(e.value == 'explicit')
                    update_triad_preview()

                ui.radio(['ratio', 'explicit'], value=state.config_mode, on_change=on_mode_change).props('inline color=purple').classes('mb-4')
                
                # Ratio configuration
                with ui.row().classes('w-full gap-6 mb-4') as ratio_container:
                    ratio_container.set_visibility(state.config_mode == 'ratio')
                    
                    def on_ratio_input():
                        state.update_derived_cells()
                        state.save()
                        update_triad_preview()
                        
                    ui.number('Max Target Cells (Fine N₁)', value=state.max_cells, format='%d', on_change=lambda e: (setattr(state, 'max_cells', int(e.value)), on_ratio_input())).props('outlined color=purple').classes('flex-1')
                    ui.number('Refinement Ratio (r ≥ 1.30)', value=state.refinement_ratio, format='%.2f', on_change=lambda e: (setattr(state, 'refinement_ratio', float(e.value)), on_ratio_input())).props('outlined color=purple').classes('flex-1')
                    ui.number('Cell Tolerance (%)', value=state.cell_tolerance * 100.0, format='%.1f', on_change=lambda e: (setattr(state, 'cell_tolerance', float(e.value)/100.0), state.save())).props('outlined color=purple suffix="%"').classes('flex-1')

                # Explicit configuration
                with ui.row().classes('w-full gap-6 mb-4') as explicit_container:
                    explicit_container.set_visibility(state.config_mode == 'explicit')
                    ui.number('Fine (N₁)', value=state.n_fine, format='%d', on_change=lambda e: (setattr(state, 'n_fine', int(e.value)), state.save(), update_triad_preview())).props('outlined color=purple').classes('flex-1')
                    ui.number('Medium (N₂)', value=state.n_medium, format='%d', on_change=lambda e: (setattr(state, 'n_medium', int(e.value)), state.save(), update_triad_preview())).props('outlined color=purple').classes('flex-1')
                    ui.number('Coarse (N₃)', value=state.n_coarse, format='%d', on_change=lambda e: (setattr(state, 'n_coarse', int(e.value)), state.save(), update_triad_preview())).props('outlined color=purple').classes('flex-1')

                # Preview Triad
                with ui.card().classes('w-full bg-purple-50 p-4 border border-purple-200 rounded-lg mt-2') as preview_card:
                    ui.label('Calculated Grid Target Hierarchy').classes('text-sm font-bold text-purple-900')
                    triad_preview_label = ui.label('').classes('text-sm text-purple-800')
                    
                def update_triad_preview():
                    state.update_derived_cells()
                    r21 = (state.n_fine / max(1, state.n_medium)) ** (1/3)
                    r32 = (state.n_medium / max(1, state.n_coarse)) ** (1/3)
                    triad_preview_label.set_text(
                        f"• Fine (N₁): {state.n_fine:,} cells | • Medium (N₂): {state.n_medium:,} cells (r₂₁ = {r21:.2f}) | • Coarse (N₃): {state.n_coarse:,} cells (r₃₂ = {r32:.2f})"
                    )
                    
                update_triad_preview()

                with ui.stepper_navigation().classes('mt-6'):
                    ui.button('Next Step', on_click=stepper.next).props('color=purple rounded')
                    ui.button('Back', on_click=stepper.previous).props('flat color=gray')
                    
            # Step 3: Cluster Settings & Node Selection
            with ui.step('Cluster Settings & Node Selection'):
                ui.label('SLURM Cluster Authentication').classes('text-lg font-semibold text-gray-800 mb-4')
                with ui.row().classes('w-full gap-6 mb-4'):
                    ui.input('Hostname', value=state.cluster_hostname, on_change=lambda e: setattr(state, 'cluster_hostname', e.value) or state.save()).props('outlined color=teal').classes('flex-1')
                    ui.input('Username', value=state.cluster_username, on_change=lambda e: setattr(state, 'cluster_username', e.value) or state.save()).props('outlined color=teal').classes('flex-1')
                    ui.input('Password', value=state.cluster_password, on_change=lambda e: setattr(state, 'cluster_password', e.value) or state.save()).props('outlined color=teal type=password').classes('flex-1')
                
                ui.label('Compute Resource & Node Selection').classes('text-lg font-semibold text-gray-800 mb-4 mt-6')
                with ui.row().classes('w-full gap-6 items-center mb-4'):
                    ui.number('Cores per Job', value=state.n_cores, format='%d', on_change=lambda e: setattr(state, 'n_cores', int(e.value)) or state.save()).props('outlined color=teal').classes('flex-1')
                    node_options = [f"hpc-core-{n}" for n in range(1, 13)] + [f"hpc-core-{n}" for n in range(14, 18)] + ['Any / Auto-assign']
                    ui.select(
                        node_options,
                        value=state.node_list if state.node_list in node_options else 'Any / Auto-assign',
                        label='Target Node',
                        on_change=lambda e: setattr(state, 'node_list', e.value) or state.save()
                    ).props('outlined color=teal').classes('flex-1')
                    ui.button('Check Node Status', on_click=query_cluster_nodes).props('outline color=teal icon=speed').classes('mt-2')

                node_status_container = ui.column().classes('w-full')
                
                with ui.stepper_navigation().classes('mt-6'):
                    ui.button('Dispatch 3-Grid Study', on_click=lambda: start_gci_study(stepper)).props('color=teal rounded icon=cloud_upload')
                    ui.button('Back', on_click=stepper.previous).props('flat color=gray')
                    
            # Step 4: Execution & Results
            with ui.step('Execution & GCI Results'):
                with ui.card().classes('w-full bg-gray-50 shadow-inner p-6 items-center'):
                    status_label = ui.label('Ready to start GCI study' if not state.is_running else 'Running 3-grid study...').classes('text-xl font-bold text-gray-700 mb-4')
                    spinner = ui.spinner('dots', size='3em', color='purple')
                    spinner.visible = state.is_running
                
                results_container = ui.column().classes('w-full mt-6')
                
                with ui.stepper_navigation().classes('mt-6'):
                    ui.button('Start New Study', on_click=lambda: setattr(state, 'is_running', False) or stepper.set_value('Geometry & Evaluation Conditions')).props('outline color=purple')
                
    if state.job_status == "completed" and state.results:
        stepper.set_value('Execution & GCI Results')
        status_label.set_text("GCI Calculation Completed Successfully!")
        draw_gci_results(state.results)
    elif state.is_running:
        stepper.set_value('Execution & GCI Results')

    if state.stl_path and not os.path.exists(state.stl_path):
        ui.notify(
            f"Saved STL path no longer exists: {state.stl_path}. Please re-upload the geometry.",
            type='warning',
            position='top',
        )
