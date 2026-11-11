"""
OpenFOAM Runner Package

This package provides utilities for running OpenFOAM CFD simulations
in an automated workflow for wing optimization.

Supports two execution modes:
    - "local"  : WSL-based execution on the local machine
    - "cluster": SSH/SLURM-based execution on an HPC cluster

Modules:
    case_generator: Creates OpenFOAM case directories with proper setup
    runner: Executes OpenFOAM simulations (serial or parallel, local or cluster)
    extractor: Post-processes results and extracts force coefficients
    cluster_runner: SSH/SCP/SLURM interface for HPC cluster execution
"""

from . import case_generator
from . import runner
from . import extractor
from . import cluster_runner

__version__ = '2.0.0'
__all__ = ['case_generator', 'runner', 'extractor', 'cluster_runner']
