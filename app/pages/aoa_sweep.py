from nicegui.elements import scene
from typing import Self
import os
import json
import asyncio
import inspect
import re
from pathlib import Path
from typing import Optional
from nicegui import ui, app, run
import numpy as np
import trimesh

# Adjust imports to your structure
from modules.openfoam_runner.runner import OpenFOAMRunner, mesh_needs_regeneration
from modules.openfoam_runner.cluster_runner import ClusterConfig, ClusterRunner
from modules.openfoam_runner.case_generator import MeshConfig
from modules.openfoam_runner.extractor import Extractor

STATE_FILE = "aoa_sweep_state.json"
WORK_DIR = os.path.abspath(os.path.join(os.getcwd(), "results", "aoa_sweep"))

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

def recover_results_from_disk(work_dir: str) -> Optional[dict]:
    """Re-extract CL/CD from completed case directories on disk."""
    if not os.path.isdir(work_dir):
        return None

    recovered = {}
    for entry in os.listdir(work_dir):
        if not entry.startswith("case_aoa_"):
            continue
        try:
            aoa = float(entry.replace("case_aoa_", ""))
        except ValueError:
            continue
        case_dir = os.path.join(work_dir, entry)
        coeffs = Extractor(case_dir).get_force_coeffs()
        if coeffs:
            cl = float(coeffs["Cl"])
            cd = float(coeffs["Cd"])
            recovered[aoa] = {
                "cl": cl,
                "cd": cd,
                "cm": float(coeffs.get("Cm", 0.0)),
                "cl_cd": (cl / cd) if abs(cd) > 1e-12 else None,
            }
        else:
            recovered[aoa] = None

    return recovered or None

class AoASweepState:
    def __init__(self):
        self.stl_path = ""
        self.velocity = 50.0
        self.ref_area = 0.5
        self.ref_length = 0.2
        self.aoa_start = -5.0
        self.aoa_end = 15.0
        self.aoa_step = 2.0
        self.n_cores = 16
        self.node_list = "hpc-core-15"
        self.cluster_hostname = "hpc-core.um.si"
        self.cluster_username = "adum"
        self.cluster_password = ""
        
        # Adaptive cell count
        self.use_adaptive_mesh = False
        self.target_cells = 5_000_000
        self.cell_tolerance = 0.05
        
        self.is_running = False
        self.results = None
        self.job_status = "idle"
        
        self.load()

    def save(self):
        with open(STATE_FILE, "w") as f:
            json.dump({
                "stl_path": self.stl_path,
                "velocity": self.velocity,
                "ref_area": self.ref_area,
                "ref_length": self.ref_length,
                "mac": self.ref_length,
                "aoa_start": self.aoa_start,
                "aoa_end": self.aoa_end,
                "aoa_step": self.aoa_step,
                "n_cores": self.n_cores,
                "node_list": self.node_list,
                "cluster_hostname": self.cluster_hostname,
                "cluster_username": self.cluster_username,
                "cluster_password": self.cluster_password,
                "use_adaptive_mesh": self.use_adaptive_mesh,
                "target_cells": self.target_cells,
                "cell_tolerance": self.cell_tolerance,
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

                    self.aoa_start = data.get("aoa_start", -5.0)
                    self.aoa_end = data.get("aoa_end", 15.0)
                    self.aoa_step = data.get("aoa_step", 2.0)
                    self.n_cores = data.get("n_cores", 16)
                    self.node_list = data.get("node_list", "hpc-core-15")
                    self.cluster_hostname = data.get("cluster_hostname", "hpc-core.um.si")
                    self.cluster_username = data.get("cluster_username", "adum")
                    self.cluster_password = data.get("cluster_password", "")
                    self.use_adaptive_mesh = data.get("use_adaptive_mesh", False)
                    self.target_cells = data.get("target_cells", 5_000_000)
                    self.cell_tolerance = data.get("cell_tolerance", 0.05)
                    self.is_running = data.get("is_running", False)
                    self.job_status = data.get("job_status", "idle")
                    self.results = data.get("results", None)
            except Exception as e:
                print(f"Failed to load state: {e}")

def render():
    state = AoASweepState()
    
    # Check if we should recover a running state
    if state.is_running:
        ui.notify("Recovered running state from previous session.")

    def refresh_geometry_scene(scene_obj):
        if scene_obj is None:
            return
        with scene_obj:
            scene_obj.clear()
            if state.stl_path and os.path.exists(state.stl_path):
                try:
                    stl_url = app.add_static_file(local_file=state.stl_path)
                    scene_obj.stl(stl_url).material('#4488ff')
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

    def run_sweep_task(aoa_list):
        # This will be run in io_bound thread
        try:
            target_node = None if state.node_list in ("Any", "Auto-assign", "", None) else state.node_list
            cfg = ClusterConfig(
                n_cores=state.n_cores,
                hostname=state.cluster_hostname,
                username=state.cluster_username,
                ssh_password=state.cluster_password if state.cluster_password else None,
                node_list=target_node
            )
            runner = OpenFOAMRunner(
                base_work_dir=WORK_DIR,
                stl_info=state.stl_path,
                velocity_mag=state.velocity,
                ref_area=state.ref_area,
                ref_length=state.ref_length,
                n_cores=state.n_cores,
                execution_mode="cluster",
                cluster_config=cfg
            )
            # The run_sweep blocks until cluster job is fully done and downloaded
            results = runner.run_sweep(
                aoa_list=aoa_list,
            )
            return results
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Sweep failed: {e}")
            raise

    async def start_sweep(stepper):
        if not state.stl_path or not os.path.exists(state.stl_path):
            ui.notify("Please upload or provide a valid STL file.", type='negative')
            return

        base_mesh_dir = os.path.join(WORK_DIR, "base_mesh")
        needs_regen, regen_reason = mesh_needs_regeneration(base_mesh_dir, state.stl_path)
        if needs_regen and os.path.exists(os.path.join(base_mesh_dir, "constant", "polyMesh")):
            ui.notify(
                f"Stale mesh detected ({regen_reason}). Regenerating with current STL.",
                type='warning',
                position='top',
            )
            
        stepper.next()
        state.is_running = True
        state.job_status = "running"
        state.results = None
        state.save()
        
        # Calculate AoAs
        aoa_list = list(np.arange(state.aoa_start, state.aoa_end + 0.001, state.aoa_step))
        
        status_label.set_text("Dispatching to cluster... (this may take hours)")
        spinner.visible = True
        
        try:
            results = await run.io_bound(run_sweep_task, aoa_list)
        except Exception as exc:
            state.is_running = False
            state.job_status = "failed"
            state.save()
            try:
                spinner.visible = False
                status_label.set_text(f"Job failed: {exc}")
                ui.notify(str(exc), type='negative', position='top')
            except Exception as ui_err:
                print(f"UI update skipped (client disconnected/reloaded): {ui_err}")
            return

        state.is_running = False
        state.job_status = "completed" if results else "failed"
        state.results = results
        state.save()

        try:
            spinner.visible = False
            if results:
                status_label.set_text("Completed successfully!")
                draw_results(results)
            else:
                status_label.set_text("Job failed. Check logs.")
        except Exception as ui_err:
            # Page was refreshed or client disconnected; state is already persisted to disk
            print(f"UI update skipped (client disconnected/reloaded): {ui_err}")

    async def handle_upload(e):
        # Save uploaded file
        try:
            os.makedirs("data", exist_ok=True)
            fname = getattr(e, "name", None)
            if not fname and hasattr(e, "file"):
                fname = getattr(e.file, "filename", getattr(e.file, "name", "unknown.stl"))
            if not fname:
                fname = "uploaded_geometry.stl"
            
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
            ui.notify(f"Upload failed: {exc}", type='negative', position='top')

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

    def draw_results(results_dict):
        if not results_dict:
            return

        try:
            import math
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots

            results_container.clear()
            with results_container:
                ui.label('Results').classes('text-2xl font-bold mb-4')

                table_rows = []
                aoas = []
                cls = []
                cds = []
                cl_cd_ratios = []
                ld_ratios = []
                for aoa, res in sorted(results_dict.items(), key=lambda item: float(item[0])):
                    aoa_val = float(aoa)
                    if res:
                        cl = float(res.get('cl', 0.0))
                        cd = float(res.get('cd', 0.0))
                        ratio = float(res.get('cl_cd')) if res.get('cl_cd') is not None else (
                            (cl / cd) if abs(cd) > 1e-12 else math.nan
                        )
                        ld = ratio
                        table_rows.append({
                            'aoa': f"{aoa_val:.2f}",
                            'cl': f"{cl:.4f}",
                            'cd': f"{cd:.4f}",
                            'cl_cd': '-' if math.isnan(ratio) else f"{ratio:.2f}",
                            'ld': '-' if math.isnan(ld) else f"{ld:.2f}",
                            'status': 'OK' if (cl != 0.0 or cd != 0.0) else 'Zero (check wing patch / STL)',
                        })
                        aoas.append(aoa_val)
                        cls.append(cl)
                        cds.append(cd)
                        cl_cd_ratios.append(ratio)
                        ld_ratios.append(ld)
                    else:
                        table_rows.append({
                            'aoa': f"{aoa_val:.2f}",
                            'cl': '-',
                            'cd': '-',
                            'cl_cd': '-',
                            'ld': '-',
                            'status': 'Failed',
                        })

                if table_rows:
                    ui.table(
                        columns=[
                            {'name': 'aoa', 'label': 'AoA (°)', 'field': 'aoa', 'align': 'left'},
                            {'name': 'cl', 'label': 'CL', 'field': 'cl', 'align': 'right'},
                            {'name': 'cd', 'label': 'CD', 'field': 'cd', 'align': 'right'},
                            {'name': 'cl_cd', 'label': 'CL/CD', 'field': 'cl_cd', 'align': 'right'},
                            {'name': 'ld', 'label': 'L/D', 'field': 'ld', 'align': 'right'},
                            {'name': 'status', 'label': 'Status', 'field': 'status', 'align': 'left'},
                        ],
                        rows=table_rows,
                        row_key='aoa',
                    ).classes('w-full mb-4')

                if not aoas:
                    ui.label(
                        "No valid coefficient data found. "
                        "Common causes: missing STL file, wing patch not captured in mesh, "
                        "or cluster download failed."
                    ).classes('text-red-600 font-medium')
                    return

                if all(cl == 0.0 and cd == 0.0 for cl, cd in zip(cls, cds)):
                    ui.label(
                        "All coefficients are zero — the mesh likely has no wing_surface patch. "
                        "Re-upload the STL and delete results/aoa_sweep/base_mesh before re-running."
                    ).classes('text-amber-700 font-medium mb-4')

                fig = make_subplots(
                    rows=2,
                    cols=2,
                    subplot_titles=("CL vs AoA", "CD vs AoA", "CL vs CD", "L/D vs AoA"),
                    vertical_spacing=0.12,
                    horizontal_spacing=0.08,
                )
                marker_style = dict(size=8)
                line_style = dict(width=2)

                fig.add_trace(
                    go.Scatter(x=aoas, y=cls, mode='lines+markers', name='CL',
                               line=dict(color='#2563eb', **line_style), marker=marker_style),
                    row=1, col=1,
                )
                fig.add_trace(
                    go.Scatter(x=aoas, y=cds, mode='lines+markers', name='CD',
                               line=dict(color='#dc2626', **line_style), marker=marker_style),
                    row=1, col=2,
                )
                fig.add_trace(
                    go.Scatter(x=cds, y=cls, mode='lines+markers', name='CL',
                               line=dict(color='#7c3aed', **line_style), marker=marker_style),
                    row=2, col=1,
                )
                fig.add_trace(
                    go.Scatter(x=aoas, y=ld_ratios, mode='lines+markers', name='L/D',
                               line=dict(color='#059669', **line_style), marker=marker_style),
                    row=2, col=2,
                )

                for row in (1, 2):
                    for col in (1, 2):
                        fig.update_xaxes(title_text='AoA (deg)', row=row, col=col)
                fig.update_xaxes(title_text='CD', row=2, col=1)

                fig.update_yaxes(title_text='CL', row=1, col=1)
                fig.update_yaxes(title_text='CD', row=1, col=2)
                fig.update_yaxes(title_text='CL', row=2, col=1)
                fig.update_yaxes(title_text='L/D', row=2, col=2)

                fig.update_layout(
                    height=760,
                    title_text='AoA Sweep — Aerodynamic Coefficients',
                    showlegend=False,
                    margin=dict(t=80, b=40),
                )
                ui.plotly(fig).classes('w-full')
        except Exception as e:
            print(f"Skipping draw_results (UI element/client no longer active): {e}")

    geometry_scene = None
    ref_area_input = None
    ref_length_input = None

    with ui.card().classes('w-full max-w-5xl mx-auto mt-8 shadow-xl rounded-xl p-0 overflow-hidden'):
        with ui.row().classes('w-full bg-blue-600 text-white p-6 items-center'):
            ui.icon('rocket_launch', size='32px')
            ui.label('Angle of Attack Sweep Configuration').classes('text-2xl font-bold ml-4 tracking-wide')
            
        with ui.stepper().props('vertical').classes('w-full p-4') as stepper:
            
            with ui.step('Geometry & Flow Conditions'):
                ui.label('Upload STL Geometry').classes('text-lg font-semibold text-gray-800 mb-2')
                
                with ui.card().classes('w-full bg-blue-50 border-2 border-dashed border-blue-300 shadow-none items-center p-6 mb-6'):
                    ui.upload(on_upload=handle_upload, auto_upload=True, max_files=1).props('flat color=blue')
                    stl_label = ui.label(f"Selected: {state.stl_path}" if state.stl_path else "No file selected").classes('text-sm text-gray-600 mt-2 font-medium')
                
                with ui.scene().classes('w-full h-64') as geometry_scene:
                    refresh_geometry_scene(geometry_scene)
                
                ui.label('Flow Conditions').classes('text-lg font-semibold text-gray-800 mb-4')
                with ui.row().classes('w-full gap-6'):
                    ui.number('Velocity (m/s)', value=state.velocity, format='%.1f', on_change=lambda e: setattr(state, 'velocity', e.value) or state.save()).props('outlined color=blue').classes('flex-1')
                    ref_area_input = ui.number('Ref Area (m²)', value=state.ref_area, format='%.3f', on_change=lambda e: setattr(state, 'ref_area', e.value) or state.save()).props('outlined color=blue').classes('flex-1')
                    ref_length_input = ui.number('Ref Length (m)', value=state.ref_length, format='%.3f', on_change=lambda e: setattr(state, 'ref_length', e.value) or state.save()).props('outlined color=blue').classes('flex-1')
                
                with ui.stepper_navigation().classes('mt-6'):
                    ui.button('Next Step', on_click=stepper.next).props('color=blue rounded')
                    
            with ui.step('Sweep & Mesh Parameters'):
                ui.label('Angle of Attack Range').classes('text-lg font-semibold text-gray-800 mb-4')
                with ui.row().classes('w-full gap-6 mb-6'):
                    ui.number('Start AoA (°)', value=state.aoa_start, format='%.1f', on_change=lambda e: setattr(state, 'aoa_start', e.value) or state.save()).props('outlined color=indigo').classes('flex-1')
                    ui.number('End AoA (°)', value=state.aoa_end, format='%.1f', on_change=lambda e: setattr(state, 'aoa_end', e.value) or state.save()).props('outlined color=indigo').classes('flex-1')
                    ui.number('Step AoA (°)', value=state.aoa_step, format='%.1f', on_change=lambda e: setattr(state, 'aoa_step', e.value) or state.save()).props('outlined color=indigo').classes('flex-1')
                
                ui.separator().classes('my-4')
                ui.label('Mesh Refinement & Cell Limit').classes('text-lg font-semibold text-gray-800 mb-2')
                ui.label(
                    'A deterministic mesh is generated once per geometry and reused for every angle. '
                    'The final mesh is capped at 4,000,000 cells.'
                ).classes('text-sm text-gray-600')

                with ui.stepper_navigation().classes('mt-6'):
                    ui.button('Next Step', on_click=stepper.next).props('color=indigo rounded')
                    ui.button('Back', on_click=stepper.previous).props('flat color=gray')
                    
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
                    ui.button('Dispatch Job', on_click=lambda: start_sweep(stepper)).props('color=teal rounded icon=cloud_upload')
                    ui.button('Back', on_click=stepper.previous).props('flat color=gray')
                    
            with ui.step('Execution & Results'):
                with ui.card().classes('w-full bg-gray-50 shadow-inner p-6 items-center'):
                    status_label = ui.label('Ready to start' if not state.is_running else 'Running...').classes('text-xl font-bold text-gray-700 mb-4')
                    spinner = ui.spinner('dots', size='3em', color='blue')
                    spinner.visible = state.is_running
                
                results_container = ui.column().classes('w-full mt-6')
                
                with ui.stepper_navigation().classes('mt-6'):
                    ui.button('Start New Sweep', on_click=lambda: setattr(state, 'is_running', False) or stepper.set_value('Geometry & Flow Conditions')).props('outline color=blue')
        
        # Recover results from disk if state is empty/incomplete but cases exist on disk
        if state.job_status == "completed":
            has_valid = state.results and any(v for v in state.results.values())
            if not has_valid:
                recovered = recover_results_from_disk(WORK_DIR)
                if recovered:
                    state.results = recovered
                    state.save()

        if state.job_status == "completed" and state.results:
            stepper.set_value('Execution & Results')
            status_label.set_text("Completed successfully!")
            draw_results(state.results)
        elif state.is_running:
            stepper.set_value('Execution & Results')

        if state.stl_path and not os.path.exists(state.stl_path):
            ui.notify(
                f"Saved STL path no longer exists: {state.stl_path}. Please re-upload the geometry.",
                type='warning',
                position='top',
            )
