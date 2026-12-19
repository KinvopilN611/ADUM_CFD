"""
vsp_exporter.py  –  runs under Python 3.13 (required by OpenVSP 3.47.0)
Usage: py -3.13 vsp_exporter.py <params.json>
"""
import json
import struct
import logging
import sys
import os
import shutil
from pathlib import Path

# ── OpenVSP Setup ──────────────────────────────────────────────────────────
# Configure logging for the exporter
logging.basicConfig(level=logging.INFO, format='[vsp_exporter] %(levelname)s: %(message)s', stream=sys.stderr)
logger = logging.getLogger(__name__)

# ── OpenVSP Setup ──────────────────────────────────────────────────────────
vsp_root = str(
    Path.home()
    / 'Downloads'
    / 'OpenVSP-3.49.0-win64-Python3.13'
    / 'OpenVSP-3.49.0-win64'
)

# Add DLL directories so _vsp.pyd can resolve its dependencies
if os.path.isdir(vsp_root):
    # Add to system PATH so subprocesses/dependent DLLs find it
    os.environ['PATH'] = vsp_root + os.pathsep + os.environ.get('PATH', '')
    for dll_dir in [vsp_root, os.path.join(vsp_root, 'python', 'openvsp', 'openvsp')]:
        if os.path.isdir(dll_dir):
            try:
                os.add_dll_directory(dll_dir)
            except Exception as dll_err:
                logger.warning(f"Could not add DLL directory {dll_dir}: {dll_err}")

# Add package parent dirs to sys.path
for pkg in ['openvsp', 'openvsp_config', 'degen_geom', 'utilities']:
    pkg_dir = os.path.join(vsp_root, 'python', pkg)
    if os.path.isdir(pkg_dir) and pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)

# Also add the main python directory to sys.path for direct module resolutions
python_dir = os.path.join(vsp_root, 'python')
if os.path.isdir(python_dir) and python_dir not in sys.path:
    sys.path.insert(0, python_dir)

try:
    # Temporarily change CWD to vsp_root to help Windows locate linked DLLs during import
    old_cwd = os.getcwd()
    os.chdir(vsp_root)
    import openvsp as vsp
    VSP_AVAILABLE = True
    if len(dir(vsp)) < 20:
        logger.warning("OpenVSP loaded but appears empty")
except Exception as e:
    logger.warning(f"Could not load OpenVSP: {e}. Only STL utility functions will work.")
    VSP_AVAILABLE = False
finally:
    try:
        os.chdir(old_cwd)
    except:
        pass
# FIXED: Guarded OpenVSP setup and added robust DLL/CWD search path resolution.
# ─────────────────────────────────────────────────────────────────────────

def split_stl_by_root(stl_path, surface_out, root_out, root_y_tolerance=0.001):
    """
    Reads an STL file (binary or ASCII) and splits it into two ASCII STL files:
    - root_out: Triangles where all three vertices have y-coordinate < root_y_tolerance
    - surface_out: All other triangles
    """
    triangles = []
    
    # Read file content
    with open(stl_path, 'rb') as f:
        header = f.read(80)
        if not header:
            logger.error(f"Empty STL file: {stl_path}")
            return 0, 0
            
        # Try to detect if binary
        # Binary STL has 4 bytes after 80-byte header for face count
        try:
            face_count_data = f.read(4)
            if len(face_count_data) < 4:
                is_binary = False
            else:
                face_count = struct.unpack('<I', face_count_data)[0]
                # Check if file size matches binary STL expectation: 80 + 4 + face_count * 50
                file_size = os.path.getsize(stl_path)
                if file_size == 84 + face_count * 50:
                    is_binary = True
                else:
                    is_binary = False
        except:
            is_binary = False

    if is_binary:
        logger.info(f"Detected binary STL with {face_count} faces")
        with open(stl_path, 'rb') as f:
            f.seek(84)
            for _ in range(face_count):
                data = f.read(50)
                if len(data) < 50: break
                # 12 floats (norm x,y,z, v1 x,y,z, v2 x,y,z, v3 x,y,z) + 2 bytes attr
                d = struct.unpack('<12fH', data)
                triangles.append({
                    'norm': (d[0], d[1], d[2]),
                    'v1': (d[3], d[4], d[5]),
                    'v2': (d[6], d[7], d[8]),
                    'v3': (d[9], d[10], d[11])
                })
    else:
        logger.info("Detected ASCII STL")
        with open(stl_path, 'r', errors='ignore') as f:
            lines = f.readlines()
            
        curr_tri = {}
        v_count = 0
        for line in lines:
            line = line.strip().lower()
            if line.startswith('facet normal'):
                parts = line.split()
                curr_tri['norm'] = (float(parts[2]), float(parts[3]), float(parts[4]))
                v_count = 0
            elif line.startswith('vertex'):
                parts = line.split()
                v_count += 1
                curr_tri[f'v{v_count}'] = (float(parts[1]), float(parts[2]), float(parts[3]))
            elif line.startswith('endfacet'):
                triangles.append(curr_tri)
                curr_tri = {}

    # Classification
    surface_tris = []
    root_tris = []
    
    for tri in triangles:
        # Root cap sits on the y=0 plane. Using y < tol would classify an
        # entire y<=0 semi-span as "root" and leave wing_surface empty.
        is_root = (abs(tri['v1'][1]) < root_y_tolerance and
                   abs(tri['v2'][1]) < root_y_tolerance and
                   abs(tri['v3'][1]) < root_y_tolerance)
        
        if is_root:
            root_tris.append(tri)
        else:
            surface_tris.append(tri)
            
    def write_ascii(path, solid_name, tris):
        with open(path, 'w') as f:
            f.write(f"solid {solid_name}\n")
            for t in tris:
                n, v1, v2, v3 = t['norm'], t['v1'], t['v2'], t['v3']
                f.write(f"  facet normal {n[0]:e} {n[1]:e} {n[2]:e}\n")
                f.write("    outer loop\n")
                f.write(f"      vertex {v1[0]:e} {v1[1]:e} {v1[2]:e}\n")
                f.write(f"      vertex {v2[0]:e} {v2[1]:e} {v2[2]:e}\n")
                f.write(f"      vertex {v3[0]:e} {v3[1]:e} {v3[2]:e}\n")
                f.write("    endloop\n")
                f.write("  endfacet\n")
            f.write(f"endsolid {solid_name}\n")

    write_ascii(surface_out, "wing_surface", surface_tris)
    write_ascii(root_out, "wing_root", root_tris)
    
    logger.info(f"Split completed: surface={len(surface_tris)} tris, root={len(root_tris)} tris")
    return len(surface_tris), len(root_tris)


def write_airfoil_file(filepath, xs, ys):
    """Write coordinates in Selig format (header row, then X Y)."""
    with open(filepath, 'w') as f:
        f.write(f"AirfoilSection\n")
        for x, y in zip(xs, ys):
            f.write(f"{x:10.6f} {y:10.6f}\n")


def export_wing(params: dict, stl_out: str, step_out: str, work_dir: str):
    # FIXED: Guard against OpenVSP load failures to prevent NameError/AttributeError
    if not VSP_AVAILABLE:
        logger.error("[vsp_exporter] Cannot export wing: OpenVSP is not loaded successfully.")
        return False, "", ""
    vsp.ClearVSPModel()
    wing_id = vsp.AddGeom("WING")
    vsp.Update()

    # One semi-span only (no mirror). OpenFOAM can use a symmetry plane at the root.
    def set_parm_safe(container_id, name, group, value):
        try:
            pid = vsp.GetParm(container_id, name, group)
            vsp.SetParmVal(pid, value)
        except:
            # Fallback: Search all parms in the container for this name
            all_parms = vsp.GetContainerParmList(container_id)
            for p in all_parms:
                if vsp.GetParmName(p).lower() == name.lower():
                    vsp.SetParmVal(p, value)
                    return True
            return False

    span_full = float(params['span'])
    # JSON must carry full span; semi = b/2. Same convention as parametric_CAD_baseline.wing_to_openvsp.
    semi = float(params.get('semi_span', span_full * 0.5))
    rc = float(params['root_chord'])
    tc = float(params['tip_chord'])
    print(
        f"[vsp_exporter] planform: full_span={span_full:.4f} m, semi={semi:.4f} m, "
        f"root_chord={rc:.4f} m, tip_chord={tc:.4f} m",
        file=sys.stderr,
    )

    set_parm_safe(wing_id, "Sym_Planar_Flag", "Sym", 0.0)
    set_parm_safe(wing_id, "TotalSpan", "WingGeom", semi)

    # OpenVSP 3.47: planform is driven on the first wing segment as Root_Chord / Tip_Chord on
    # group "XSec_1". Setting "Chord" on "XSecCurve_0"/"_1" does NOT update the wing (values
    # stay at defaults ~4 m / 1 m), which looks like span vs chord "inverted" in the STL.
    vsp.SetParmVal(wing_id, "Root_Chord", "XSec_1", rc)
    vsp.SetParmVal(wing_id, "Tip_Chord", "XSec_1", tc)
    vsp.SetParmVal(wing_id, "Sweep", "XSec_1", float(params['sweep_LE']))
    vsp.SetParmVal(wing_id, "Dihedral", "XSec_1", float(params['dihedral']))
    set_parm_safe(wing_id, "Twist", "XSec_0", float(params.get('twist_root', 0.0)))
    set_parm_safe(wing_id, "Twist", "XSec_1", float(params.get('twist_tip', -2.0)))

    vsp.Update()

    # Airfoil shapes
    xsec_surf = vsp.GetXSecSurf(wing_id, 0)
    vsp.ChangeXSecShape(xsec_surf, 0, vsp.XS_FILE_AIRFOIL)
    vsp.ChangeXSecShape(xsec_surf, 1, vsp.XS_FILE_AIRFOIL)

    root_dat = os.path.join(work_dir, "root.dat")
    tip_dat  = os.path.join(work_dir, "tip.dat")
    write_airfoil_file(root_dat, params['root_x'], params['root_y'])
    write_airfoil_file(tip_dat,  params['tip_x'],  params['tip_y'])

    vsp.ReadFileAirfoil(vsp.GetXSec(xsec_surf, 0), root_dat)
    vsp.ReadFileAirfoil(vsp.GetXSec(xsec_surf, 1), tip_dat)

    # Tessellation
    # FIXED: NumU/NumW do not exist in OpenVSP 3.47+; correct names are Tess_U/Tess_W
    set_parm_safe(wing_id, "Tess_U", "Shape", 80)   # FIXED: chordwise: ~80 pts/section
    set_parm_safe(wing_id, "Tess_W", "Shape", 100)  # FIXED: spanwise: ~100 pts total
    set_parm_safe(wing_id, "CapTipFlag", "WingGeom", 1.0) 

    # Also set on each XSec individually as fallback (OpenVSP version differences)
    xsec_surf_tess = vsp.GetXSecSurf(wing_id, 0)
    n_xsec = vsp.GetNumXSec(xsec_surf_tess)
    for i in range(n_xsec):
        xsec_id = vsp.GetXSec(xsec_surf_tess, i)
        try:
            tess_pid = vsp.GetXSecParm(xsec_id, "SectTess_U")
            vsp.SetParmVal(tess_pid, 60)  # FIXED: chordwise per-section tessellation
        except:
            pass

    # FIXED: vsp.Update() moved to AFTER tessellation is set
    vsp.Update()
    vsp.Update()

    # FIXED: Confirm tessellation was accepted
    try:
        tess_u_val = vsp.GetParmVal(vsp.FindParm(wing_id, "Tess_U", "Shape"))
        tess_w_val = vsp.GetParmVal(vsp.FindParm(wing_id, "Tess_W", "Shape"))
        print(f"[vsp_exporter] tessellation readback: Tess_U={tess_u_val:.0f}, "
              f"Tess_W={tess_w_val:.0f}", file=sys.stderr)
    except Exception as e:
        print(f"[vsp_exporter] tessellation readback failed: {e} — "
              f"STL may be under-tessellated", file=sys.stderr)

    # Confirm OpenVSP accepted planform (catches API/group mismatches across versions)
    try:
        ts = vsp.GetParmVal(vsp.FindParm(wing_id, "TotalSpan", "WingGeom"))
        r1 = vsp.GetParmVal(vsp.FindParm(wing_id, "Root_Chord", "XSec_1"))
        t1 = vsp.GetParmVal(vsp.FindParm(wing_id, "Tip_Chord", "XSec_1"))
        mn = vsp.GetGeomBBoxMin(wing_id)
        mx = vsp.GetGeomBBoxMax(wing_id)
        dx, dy, dz = mx.x() - mn.x(), mx.y() - mn.y(), mx.z() - mn.z()
        print(
            f"[vsp_exporter] readback: TotalSpan={ts:.4f} Root_Chord={r1:.4f} Tip_Chord={t1:.4f} | "
            f"bbox dX,dY,dZ=({dx:.4f},{dy:.4f},{dz:.4f})",
            file=sys.stderr,
        )
    except Exception as e:
        print(f"[vsp_exporter] readback/bbox warning: {e}", file=sys.stderr)

    # Remove old outputs
    for p in [stl_out, step_out]:
        if os.path.exists(p): os.remove(p)

    vsp.ExportFile(step_out, vsp.SET_ALL, vsp.EXPORT_STEP)
    vsp.ExportFile(stl_out,  vsp.SET_ALL, vsp.EXPORT_STL)

    ok_stl  = os.path.exists(stl_out)
    ok_step = os.path.exists(step_out)
    
    surface_stl_path = ""
    root_stl_path = ""

    if ok_stl:
        # Split the STL
        surface_stl_path = stl_out.replace(".stl", "_surface.stl")
        root_stl_path = stl_out.replace(".stl", "_root.stl")
        
        n_surf, n_root = split_stl_by_root(stl_out, surface_stl_path, root_stl_path)
        
        # FIXED: Validate STL density before returning — coarse STL causes snappy failure
        MIN_SURFACE_TRIANGLES = 3000
        if n_surf < MIN_SURFACE_TRIANGLES:
            logger.critical(
                f"STL too coarse: {n_surf} surface triangles (minimum {MIN_SURFACE_TRIANGLES}). "
                f"Check tessellation parameters. This geometry will be rejected by snappyHexMesh."
            )
            return False, "", ""
        
        if n_root == 0:
            logger.warning("No root cap triangles found. Falling back to using full STL as surface.")
            # Ensure surface_stl_path has content even if root is empty
            # split_stl_by_root already writes it, but let's be safe
            if n_surf == 0:
                shutil.copy(stl_out, surface_stl_path)
    
    print(f"[vsp_exporter] STL:  {'OK  ' if ok_stl  else 'FAIL'} {stl_out}")
    print(f"[vsp_exporter] STEP: {'OK  ' if ok_step else 'FAIL'} {step_out}")
    return ok_stl, surface_stl_path, root_stl_path


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: py -3.13 vsp_exporter.py <params.json>", file=sys.stderr)
        sys.exit(1)

    with open(sys.argv[1], 'r') as f:
        params = json.load(f)

    stl_path  = params['stl_path']
    step_path = params['step_path']
    work_dir  = os.path.dirname(os.path.abspath(sys.argv[1]))

    success, surface_path, root_path = export_wing(params, stl_path, step_path, work_dir)
    
    # Output the result as JSON to stdout
    print(json.dumps({
        "success": success,
        "surface": surface_path,
        "root": root_path,
        "geometry_version": params.get("geometry_version", "fix-twist-v1")
    }))
    
    sys.exit(0 if success else 1)
