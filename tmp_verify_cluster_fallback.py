import numpy as np
from pathlib import Path
from multi_fidelity_campaign import MultiFidelityEvaluator, get_conservative_bounds

bounds = get_conservative_bounds(n_params=9)
x = np.array([(lo + hi) / 2.0 for lo, hi in bounds], dtype=float)

obj = MultiFidelityEvaluator.__new__(MultiFidelityEvaluator)
obj.target_area = 0.3
obj.of_runs_dir = Path('results/of_runs')
obj.n_cores = 4
obj.mesh_settings = {}
obj.solver_settings = {'end_time': 500}
obj.mesh_config = None
obj.execution_mode = 'cluster'
obj.cluster_config = {'hostname': 'example', 'username': 'user', 'remote_base_dir': '/tmp'}

calls = []

def fake_cluster(wing, actual_area, xfoil_stall_aoa):
    print('FAKE_CLUSTER')
    calls.append('cluster')
    return None


def fake_local(wing, actual_area, xfoil_stall_aoa):
    print('FAKE_LOCAL')
    calls.append('local')
    return [(0.0, 0.9, 0.02, 0.0), (5.0, 1.4, 0.03, 0.0), (10.0, 1.6, 0.04, 0.0), (12.0, 1.5, 0.05, 0.0)]

obj.run_adaptive_polar_cfd = fake_cluster
obj._run_adaptive_polar_cfd_local = fake_local
result = obj.evaluate(x, 2)
print('has_result', result is not None)
print('clmax', result['CLmax'] if result else None)
print('calls', calls)
