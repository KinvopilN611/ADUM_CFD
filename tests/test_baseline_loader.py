"""
test_baseline_loader.py
=======================
Unit tests for baseline-anchored search space functionality.
Validates bounds computation, config loading, and CLI integration.
"""

import pytest
import tempfile
import numpy as np
from pathlib import Path
import yaml
import json
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config.baseline_loader import (
    BaselineConfig, 
    load_baseline_config, 
    create_default_baseline_config,
    DEFAULT_PHYSICAL_CONSTRAINTS
)


class TestBaselineConfig:
    """Test baseline parameter configuration and bounds computation."""
    
    @pytest.fixture
    def param_names(self):
        return [
            'semi_span', 'taper_ratio', 'twist_tip', 'sweep_LE',
            'root_tc', 'root_max_camber', 'root_camber_pos', 
            'tip_tc', 'tip_max_camber'
        ]
    
    @pytest.fixture
    def baseline_params(self):
        return {
            'semi_span': 0.9,
            'taper_ratio': 0.5,
            'twist_tip': -3.0,
            'sweep_LE': 0.0,
            'root_tc': 0.12,
            'root_max_camber': 0.02,
            'root_camber_pos': 0.3,
            'tip_tc': 0.10,
            'tip_max_camber': 0.01,
        }
    
    def test_baseline_vector_creation(self, param_names, baseline_params):
        """Test that baseline_vector is correctly ordered."""
        config = BaselineConfig(baseline_params, param_names)
        baseline_vec = config.get_baseline_vector()
        
        assert len(baseline_vec) == len(param_names)
        assert baseline_vec[0] == 0.9  # semi_span
        assert baseline_vec[1] == 0.5  # taper_ratio
        assert baseline_vec[2] == -3.0  # twist_tip
    
    def test_bounds_computation_basic(self, param_names, baseline_params):
        """Test basic ±12% bounds computation."""
        config = BaselineConfig(baseline_params, param_names, bound_fraction=0.12)
        bounds = config.compute_bounds()
        
        assert len(bounds) == len(param_names)
        
        # Check semi_span: 0.9 * (1 ± 0.12)
        lower, upper = bounds[0]
        assert abs(lower - 0.9 * 0.88) < 1e-6
        assert abs(upper - 0.9 * 1.12) < 1e-6
    
    def test_bounds_physical_constraints(self, param_names, baseline_params):
        """Test that physical constraints clamp computed bounds."""
        config = BaselineConfig(baseline_params, param_names, bound_fraction=0.12)
        bounds = config.compute_bounds()
        
        # root_tc should be clamped between [0.04, 0.25]
        # baseline 0.12 * (1 ± 0.12) = [0.1056, 0.1344], which is within [0.04, 0.25]
        # So no clamping should occur here
        root_tc_bounds = bounds[4]
        assert abs(root_tc_bounds[0] - 0.12 * 0.88) < 1e-6
        assert abs(root_tc_bounds[1] - 0.12 * 1.12) < 1e-6
    
    def test_bounds_aggressive_expansion_clamped(self, param_names):
        """Test that aggressive expansion is clamped by physical constraints."""
        # Set baseline close to a physical boundary
        baseline_params = {
            'semi_span': 2.4,  # Close to upper bound of 2.5
            'taper_ratio': 0.5,
            'twist_tip': -3.0,
            'sweep_LE': 0.0,
            'root_tc': 0.12,
            'root_max_camber': 0.02,
            'root_camber_pos': 0.3,
            'tip_tc': 0.10,
            'tip_max_camber': 0.01,
        }
        
        config = BaselineConfig(baseline_params, param_names, bound_fraction=0.12)
        bounds = config.compute_bounds()
        
        # semi_span upper should be clamped to 2.5
        lower, upper = bounds[0]
        assert upper == 2.5  # Should be clamped
        assert lower < 2.4  # But lower should still be lower than baseline
    
    def test_small_baseline_with_epsilon(self, param_names):
        """Test handling of very small baseline values near zero."""
        baseline_params = {
            'semi_span': 0.9,
            'taper_ratio': 0.5,
            'twist_tip': -3.0,
            'sweep_LE': 0.001,  # Very small
            'root_tc': 0.12,
            'root_max_camber': 0.02,
            'root_camber_pos': 0.3,
            'tip_tc': 0.10,
            'tip_max_camber': 0.01,
        }
        
        config = BaselineConfig(baseline_params, param_names, bound_fraction=0.12)
        bounds = config.compute_bounds()
        
        # For sweep_LE ≈ 0.001, bounds should still be valid
        lower, upper = bounds[3]
        assert lower < upper
        assert lower != upper  # Not degenerate


class TestConfigFileLoading:
    """Test loading baseline config from YAML/JSON files."""
    
    @pytest.fixture
    def param_names(self):
        return [
            'semi_span', 'taper_ratio', 'twist_tip', 'sweep_LE',
            'root_tc', 'root_max_camber', 'root_camber_pos', 
            'tip_tc', 'tip_max_camber'
        ]
    
    def test_create_default_config(self, tmp_path, param_names):
        """Test creating a default baseline.yaml file."""
        config_path = tmp_path / "baseline.yaml"
        create_default_baseline_config(config_path)
        
        assert config_path.exists()
        
        with open(config_path) as f:
            data = yaml.safe_load(f)
        
        assert 'baseline_params' in data
        assert 'bound_fraction' in data
        assert 'physical_constraints' in data
        assert data['bound_fraction'] == 0.12
    
    def test_load_yaml_config(self, tmp_path, param_names):
        """Test loading YAML config."""
        config_path = tmp_path / "baseline.yaml"
        
        config_data = {
            'bound_fraction': 0.15,
            'baseline_params': {
                'semi_span': 1.0,
                'taper_ratio': 0.4,
                'twist_tip': -2.5,
                'sweep_LE': 2.0,
                'root_tc': 0.14,
                'root_max_camber': 0.025,
                'root_camber_pos': 0.35,
                'tip_tc': 0.11,
                'tip_max_camber': 0.012,
            }
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)
        
        config = load_baseline_config(config_path, param_names)
        assert config.bound_fraction == 0.15
        assert config.baseline_params['semi_span'] == 1.0
    
    def test_load_json_config(self, tmp_path, param_names):
        """Test loading JSON config."""
        config_path = tmp_path / "baseline.json"
        
        config_data = {
            'bound_fraction': 0.10,
            'baseline_params': {
                'semi_span': 0.8,
                'taper_ratio': 0.6,
                'twist_tip': -4.0,
                'sweep_LE': -1.0,
                'root_tc': 0.11,
                'root_max_camber': 0.018,
                'root_camber_pos': 0.32,
                'tip_tc': 0.09,
                'tip_max_camber': 0.009,
            }
        }
        
        with open(config_path, 'w') as f:
            json.dump(config_data, f)
        
        config = load_baseline_config(config_path, param_names)
        assert config.bound_fraction == 0.10
        assert config.baseline_params['sweep_LE'] == -1.0
    
    def test_override_bound_fraction(self, tmp_path, param_names):
        """Test runtime override of bound_fraction."""
        config_path = tmp_path / "baseline.yaml"
        
        config_data = {
            'bound_fraction': 0.12,
            'baseline_params': {
                'semi_span': 0.9,
                'taper_ratio': 0.5,
                'twist_tip': -3.0,
                'sweep_LE': 0.0,
                'root_tc': 0.12,
                'root_max_camber': 0.02,
                'root_camber_pos': 0.3,
                'tip_tc': 0.10,
                'tip_max_camber': 0.01,
            }
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)
        
        # Load with override
        config = load_baseline_config(config_path, param_names, bound_fraction_override=0.25)
        assert config.bound_fraction == 0.25
    
    def test_missing_config_raises_error(self, tmp_path):
        """Test that missing config file raises FileNotFoundError."""
        config_path = tmp_path / "nonexistent.yaml"
        param_names = ['semi_span']
        
        with pytest.raises(FileNotFoundError):
            load_baseline_config(config_path, param_names)
    
    def test_invalid_config_raises_error(self, tmp_path, param_names):
        """Test that invalid config (missing baseline_params) raises ValueError."""
        config_path = tmp_path / "baseline.yaml"
        
        config_data = {
            'bound_fraction': 0.12,
            # Missing 'baseline_params'
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)
        
        with pytest.raises(ValueError):
            load_baseline_config(config_path, param_names)


class TestBoundsValidation:
    """Test bounds validation and edge cases."""
    
    @pytest.fixture
    def param_names(self):
        return [
            'semi_span', 'taper_ratio', 'twist_tip', 'sweep_LE',
            'root_tc', 'root_max_camber', 'root_camber_pos', 
            'tip_tc', 'tip_max_camber'
        ]
    
    def test_all_bounds_are_valid_ranges(self, param_names):
        """Test that all computed bounds are valid (lower < upper)."""
        baseline_params = {
            'semi_span': 0.9,
            'taper_ratio': 0.5,
            'twist_tip': -3.0,
            'sweep_LE': 0.0,
            'root_tc': 0.12,
            'root_max_camber': 0.02,
            'root_camber_pos': 0.3,
            'tip_tc': 0.10,
            'tip_max_camber': 0.01,
        }
        
        config = BaselineConfig(baseline_params, param_names, bound_fraction=0.12)
        bounds = config.compute_bounds()
        
        for i, (lower, upper) in enumerate(bounds):
            assert lower < upper, f"Bound {i} ({param_names[i]}) is invalid: [{lower}, {upper}]"
    
    def test_bounds_respect_physical_constraints(self, param_names):
        """Test that bounds stay within physical constraints."""
        baseline_params = {
            'semi_span': 0.9,
            'taper_ratio': 0.5,
            'twist_tip': -3.0,
            'sweep_LE': 0.0,
            'root_tc': 0.12,
            'root_max_camber': 0.02,
            'root_camber_pos': 0.3,
            'tip_tc': 0.10,
            'tip_max_camber': 0.01,
        }
        
        config = BaselineConfig(baseline_params, param_names, bound_fraction=0.12)
        bounds = config.compute_bounds()
        
        # Verify bounds stay within physical constraints
        for i, pname in enumerate(param_names):
            if pname in DEFAULT_PHYSICAL_CONSTRAINTS:
                phys_lower, phys_upper = DEFAULT_PHYSICAL_CONSTRAINTS[pname]
                computed_lower, computed_upper = bounds[i]
                assert computed_lower >= phys_lower, f"{pname} lower bound violated"
                assert computed_upper <= phys_upper, f"{pname} upper bound violated"


class TestParamValidation:
    """Test parameter validation during baseline config creation."""
    
    @pytest.fixture
    def param_names(self):
        return [
            'semi_span', 'taper_ratio', 'twist_tip', 'sweep_LE',
            'root_tc', 'root_max_camber', 'root_camber_pos', 
            'tip_tc', 'tip_max_camber'
        ]
    
    def test_missing_baseline_param_raises_error(self, param_names):
        """Test that missing baseline parameter raises ValueError."""
        incomplete_baseline = {
            'semi_span': 0.9,
            'taper_ratio': 0.5,
            # Missing other params
        }
        
        with pytest.raises(ValueError, match="missing parameter"):
            BaselineConfig(incomplete_baseline, param_names)
    
    def test_extra_baseline_params_ignored(self, param_names):
        """Test that extra baseline parameters are gracefully ignored."""
        baseline_params = {
            'semi_span': 0.9,
            'taper_ratio': 0.5,
            'twist_tip': -3.0,
            'sweep_LE': 0.0,
            'root_tc': 0.12,
            'root_max_camber': 0.02,
            'root_camber_pos': 0.3,
            'tip_tc': 0.10,
            'tip_max_camber': 0.01,
            'extra_param': 999.0,  # Extra param, should be ignored
        }
        
        config = BaselineConfig(baseline_params, param_names)
        assert len(config.param_names) == len(param_names)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
