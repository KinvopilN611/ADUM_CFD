"""
OpenFOAM Runner Package

This package provides utilities for running OpenFOAM CFD simulations
in an automated workflow for wing optimization.

Modules:
    case_generator: Creates OpenFOAM case directories with proper setup
    runner: Executes OpenFOAM simulations (serial or parallel)
    extractor: Post-processes results and extracts force coefficients
"""

"""
OpenFOAM Runner Package

This package provides utilities for running OpenFOAM CFD simulations
in an automated workflow for wing optimization.

Modules:
    case_generator: Creates OpenFOAM case directories with proper setup
    runner: Executes OpenFOAM simulations (serial or parallel)
    extractor: Post-processes results and extracts force coefficients
"""

from . import case_generator
from . import runner
from . import extractor

__version__ = '1.0.0'
__all__ = ['case_generator', 'runner', 'extractor']
__version__ = '1.0.0'