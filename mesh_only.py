from pathlib import Path
import re
import numpy as np
from multi_fidelity_campaign import build_wing_from_vector, wing_to_stl
from modules.openfoam_runner.compute_profiles import LOCAL_PROFILE
from modules.openfoam_runner.runner import OpenFOAMRunner
x = np.array([1.0,0.5,-1.0,10.0,0.12,0.02,0.4,0.12,0.02], dtype=float)
w = build_wing_from_vector(x, target_area=0.3889)
work = Path('results/of_runs/mesh_only_explicit')
info = wing_to_stl(w, work/'wing_surface.stl', target_area=0.3889)
r = OpenFOAMRunner(base_work_dir=str(work), stl_info=info, n_cores=LOCAL_PROFILE.n_cores,
                   execution_mode='local', compute_profile=LOCAL_PROFILE)
m = r.ensure_mesh(info, r.mesh_config)
d = Path(m['local_dir'])
t = (d/'constant/polyMesh/boundary').read_text(errors='replace')
mf = re.search(r'(?ms)^\s*wing_surface\s*$.*?nFaces\s+(\d+)', t)
print('mesh dir:', d)
print('cell count:', m['quality']['n_cells'])
print('wing_surface nFaces:', mf.group(1) if mf else 'missing')
