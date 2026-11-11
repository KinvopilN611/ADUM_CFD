"""
baseline_loader.py
==================
Load and manage baseline wing parameters with dynamic bound computation.
Enables baseline-anchored search space for multi-fidelity BO.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, ClassVar
import json
import yaml
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ParameterBounds:
    """Single parameter min/max range."""
    min: float
    max: float

    def __post_init__(self):
        self.min = float(self.min)
        self.max = float(self.max)
        if not self.min < self.max:
            raise ValueError(f"Bounds must satisfy min < max; got ({self.min}, {self.max})")

    def as_tuple(self) -> Tuple[float, float]:
        return (float(self.min), float(self.max))


@dataclass
class DesignBounds:
    """Validated 9-parameter design space for the BO campaign."""
    semi_span: ParameterBounds
    taper_ratio: ParameterBounds
    twist_tip: ParameterBounds
    sweep_LE: ParameterBounds
    root_tc: ParameterBounds
    root_max_camber: ParameterBounds
    root_camber_pos: ParameterBounds
    tip_tc: ParameterBounds
    tip_max_camber: ParameterBounds

    PARAM_NAMES: ClassVar[List[str]] = [
        "semi_span",
        "taper_ratio",
        "twist_tip",
        "sweep_LE",
        "root_tc",
        "root_max_camber",
        "root_camber_pos",
        "tip_tc",
        "tip_max_camber",
    ]

    @classmethod
    def default_9d(cls) -> "DesignBounds":
        return cls(
            semi_span=ParameterBounds(0.5, 2.5),
            taper_ratio=ParameterBounds(0.2, 0.95),
            twist_tip=ParameterBounds(-15.0, 5.0),
            sweep_LE=ParameterBounds(-10.0, 30.0),
            root_tc=ParameterBounds(0.04, 0.25),
            root_max_camber=ParameterBounds(0.0, 0.10),
            root_camber_pos=ParameterBounds(0.2, 0.6),
            tip_tc=ParameterBounds(0.04, 0.25),
            tip_max_camber=ParameterBounds(0.0, 0.10),
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DesignBounds":
        normalized = {}
        for name in cls.PARAM_NAMES:
            if isinstance(data, dict) and name in data:
                value = data[name]
                if isinstance(value, (tuple, list)) and len(value) == 2:
                    normalized[name] = ParameterBounds(float(value[0]), float(value[1]))
                elif isinstance(value, dict) and "min" in value and "max" in value:
                    normalized[name] = ParameterBounds(float(value["min"]), float(value["max"]))
                else:
                    raise ValueError(f"Invalid bounds for {name}: {value!r}")
            else:
                raise ValueError(f"Missing bounds for {name} in design bounds config")
        return cls(**normalized)

    @classmethod
    def from_list(cls, values: List[Tuple[float, float]]) -> "DesignBounds":
        if len(values) != len(cls.PARAM_NAMES):
            raise ValueError(f"Expected {len(cls.PARAM_NAMES)} bounds, got {len(values)}")
        data = {name: bounds for name, bounds in zip(cls.PARAM_NAMES, values)}
        return cls.from_dict(data)

    def as_dict(self) -> Dict[str, Dict[str, float]]:
        return {
            name: {"min": getattr(self, name).min, "max": getattr(self, name).max}
            for name in self.PARAM_NAMES
        }

    def as_list(self) -> List[Tuple[float, float]]:
        return [getattr(self, name).as_tuple() for name in self.PARAM_NAMES]

    def validate(self) -> None:
        for name in self.PARAM_NAMES:
            param = getattr(self, name)
            if param.min >= param.max:
                raise ValueError(f"{name} bounds must satisfy min < max")
        if self.root_tc.min < self.tip_tc.min:
            raise ValueError("root_tc min must not be less than tip_tc min")
        if self.root_tc.max < self.tip_tc.max:
            raise ValueError("root_tc max must not be less than tip_tc max")
        if self.root_max_camber.min < self.tip_max_camber.min:
            raise ValueError("root_max_camber min must not be less than tip_max_camber min")
        if self.root_max_camber.max < self.tip_max_camber.max:
            raise ValueError("root_max_camber max must not be less than tip_max_camber max")
        if self.twist_tip.min < -15.0 or self.twist_tip.max > 5.0:
            raise ValueError("twist_tip should remain within the physical operating range")
        if self.sweep_LE.min < -10.0 or self.sweep_LE.max > 30.0:
            raise ValueError("sweep_LE should remain within the physical operating range")

    def set_value(self, name: str, bound: str, value: float) -> None:
        if name not in self.PARAM_NAMES:
            raise KeyError(f"Unknown parameter: {name}")
        if bound not in {"min", "max"}:
            raise ValueError("bound must be 'min' or 'max'")
        current = getattr(self, name)
        if bound == "min":
            current.min = float(value)
        else:
            current.max = float(value)
        self.validate()


# Physical constraint ranges (fallback if not specified in config)
DEFAULT_PHYSICAL_CONSTRAINTS = {
    'semi_span': (0.5, 2.5),           # meters
    'taper_ratio': (0.2, 0.95),        # dimensionless
    'twist_tip': (-15.0, 5.0),         # degrees
    'sweep_LE': (-10.0, 30.0),         # degrees
    'root_tc': (0.04, 0.25),           # thickness/chord
    'root_max_camber': (0.0, 0.10),    # fraction of chord
    'root_camber_pos': (0.2, 0.6),     # fraction of chord
    'tip_tc': (0.04, 0.25),            # thickness/chord
    'tip_max_camber': (0.0, 0.10),     # fraction of chord
}


class BaselineConfig:
    """Manages baseline parameters and computes dynamic search bounds."""
    
    def __init__(self, 
                 baseline_params: Dict[str, float],
                 param_names: List[str],
                 bound_fraction: float = 0.12,
                 physical_constraints: Optional[Dict[str, Tuple[float, float]]] = None):
        """
        Initialize baseline config.
        
        Args:
            baseline_params: Dict mapping param name -> baseline value
            param_names: Ordered list of parameter names (for indexing)
            bound_fraction: Fraction for ±N% bounds (default 0.12 = 12%)
            physical_constraints: Dict of param_name -> (min, max) physical bounds.
                                  Falls back to DEFAULT_PHYSICAL_CONSTRAINTS if not provided.
        """
        self.param_names = param_names
        self.bound_fraction = bound_fraction
        self.physical_constraints = physical_constraints or DEFAULT_PHYSICAL_CONSTRAINTS
        
        # Validate and store baseline
        self.baseline_params = {}
        for pname in param_names:
            if pname not in baseline_params:
                raise ValueError(f"Baseline missing parameter: {pname}")
            self.baseline_params[pname] = float(baseline_params[pname])
        
        logger.info(f"Baseline config initialized: bound_fraction={bound_fraction:.2%}")
    
    def get_baseline_vector(self) -> np.ndarray:
        """Return baseline as numpy array in parameter order."""
        return np.array([self.baseline_params[pname] for pname in self.param_names])
    
    def compute_bounds(self) -> List[Tuple[float, float]]:
        """
        Compute search bounds as ±bound_fraction around baseline,
        clamped to physical constraints.
        
        Returns:
            List of (lower, upper) tuples for each parameter.
        """
        bounds = []
        for pname in self.param_names:
            baseline_val = self.baseline_params[pname]
            
            # Compute ±bound_fraction around baseline
            lower = baseline_val * (1.0 - self.bound_fraction)
            upper = baseline_val * (1.0 + self.bound_fraction)
            
            # Clamp to physical constraints
            if pname in self.physical_constraints:
                phys_lower, phys_upper = self.physical_constraints[pname]
                lower = max(lower, phys_lower)
                upper = min(upper, phys_upper)
            
            # Sanity check: ensure lower < upper
            if lower >= upper:
                logger.warning(
                    f"Bound inversion for {pname}: baseline={baseline_val}, "
                    f"computed=[{lower}, {upper}]. Using tight range around baseline."
                )
                mid = baseline_val
                epsilon = 0.001 * abs(mid) if abs(mid) > 1e-6 else 0.001
                lower = mid - epsilon
                upper = mid + epsilon
            
            bounds.append((float(lower), float(upper)))
        
        return bounds
    
    def print_summary(self) -> None:
        """Print a formatted table of baseline params and bounds."""
        bounds = self.compute_bounds()
        
        print("\n" + "=" * 90)
        print("BASELINE-ANCHORED SEARCH SPACE")
        print("=" * 90)
        print(f"Bound Fraction: {self.bound_fraction:.2%}")
        print("-" * 90)
        print(f"{'Parameter':<20} {'Baseline':>15} {'Lower':>15} {'Upper':>15} {'±%':>8}")
        print("-" * 90)
        
        for pname, (lower, upper) in zip(self.param_names, bounds):
            baseline_val = self.baseline_params[pname]
            # Compute actual ± from baseline
            if abs(baseline_val) > 1e-6:
                pct = 100.0 * (upper - baseline_val) / abs(baseline_val)
            else:
                pct = 0.0
            print(f"{pname:<20} {baseline_val:>15.6f} {lower:>15.6f} {upper:>15.6f} {pct:>7.1f}%")
        
        print("=" * 90 + "\n")


def load_baseline_config(config_path: Path, 
                        param_names: List[str],
                        bound_fraction_override: Optional[float] = None) -> BaselineConfig:
    """
    Load baseline configuration from YAML or JSON file.
    
    Args:
        config_path: Path to baseline.yaml or baseline.json
        param_names: Ordered list of parameter names
        bound_fraction_override: If provided, overrides bound_fraction from config
        
    Returns:
        BaselineConfig instance
        
    Raises:
        FileNotFoundError: If config file not found
        ValueError: If config is malformed
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Baseline config not found: {config_path}")
    
    # Load config based on extension
    with open(config_path, 'r') as f:
        if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
            config_dict = yaml.safe_load(f)
        elif config_path.suffix.lower() == '.json':
            config_dict = json.load(f)
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix}")
    
    if not isinstance(config_dict, dict):
        raise ValueError(f"Config must be a dict/object, got {type(config_dict)}")
    
    # Extract baseline params
    baseline_params = config_dict.get('baseline_params', {})
    if not baseline_params:
        raise ValueError("Config missing 'baseline_params' section")
    
    # Extract bound_fraction (use override if provided)
    bound_fraction = bound_fraction_override if bound_fraction_override is not None else config_dict.get('bound_fraction', 0.12)
    
    # Extract physical constraints (optional)
    physical_constraints = config_dict.get('physical_constraints')
    
    logger.info(f"Loaded baseline config from {config_path}")
    
    return BaselineConfig(
        baseline_params=baseline_params,
        param_names=param_names,
        bound_fraction=bound_fraction,
        physical_constraints=physical_constraints
    )


def create_default_baseline_config(config_path: Path) -> None:
    """
    Create a default baseline.yaml file if it doesn't exist.
    
    Args:
        config_path: Path where baseline.yaml should be created
    """
    default_config = {
        'bound_fraction': 0.12,
        'baseline_params': {
            'semi_span': 0.9,          # meters
            'taper_ratio': 0.5,        # dimensionless
            'twist_tip': -3.0,         # degrees
            'sweep_LE': 0.0,           # degrees
            'root_tc': 0.12,           # thickness/chord
            'root_max_camber': 0.02,   # fraction of chord
            'root_camber_pos': 0.3,    # fraction of chord
            'tip_tc': 0.10,            # thickness/chord
            'tip_max_camber': 0.01,    # fraction of chord
        },
        'physical_constraints': {
            'semi_span': [0.5, 2.5],
            'taper_ratio': [0.2, 0.95],
            'twist_tip': [-15.0, 5.0],
            'sweep_LE': [-10.0, 30.0],
            'root_tc': [0.04, 0.25],
            'root_max_camber': [0.0, 0.10],
            'root_camber_pos': [0.2, 0.6],
            'tip_tc': [0.04, 0.25],
            'tip_max_camber': [0.0, 0.10],
        }
    }
    
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(default_config, f, default_flow_style=False, sort_keys=False)
    
    logger.info(f"Created default baseline config at {config_path}")
