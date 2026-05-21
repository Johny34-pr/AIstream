"""Integration tests for EventDetector with configuration system."""

import pytest

from cv.src.config import AppConfig, TableConfig, load_config
from cv.src.pipeline.events import EventDetector


class TestEventDetectorConfigurationIntegration:
    """Test EventDetector integration with configuration system."""
    
    def test_event_detector_with_app_config(self):
        """Verify EventDetector can be initialized with AppConfig."""
        # Load default configuration
        config = AppConfig()
        
        # Prepare table configuration for EventDetector
        table_config = {
            "bounds": config.table.bounds,
            "pockets": config.table.pockets,
            "collision_threshold": config.table.collision_threshold
        }
        
        # Initialize EventDetector
        detector = EventDetector(table_bounds=table_config)
        
        # Verify configuration was loaded correctly
        assert detector.table_bounds["x_min"] == config.table.bounds["x_min"]
        assert detector.table_bounds["x_max"] == config.table.bounds["x_max"]
        assert detector.table_bounds["y_min"] == config.table.bounds["y_min"]
        assert detector.table_bounds["y_max"] == config.table.bounds["y_max"]
        assert detector.collision_threshold == config.table.collision_threshold
        assert len(detector.pockets) == len(config.table.pockets)
    
    def test_event_detector_with_yaml_config(self):
        """Verify EventDetector can be initialized with YAML configuration."""
        # Load configuration from YAML file
        config = load_config("cv/config.yaml")
        
        # Prepare table configuration for EventDetector
        table_config = {
            "bounds": config.table.bounds,
            "pockets": config.table.pockets,
            "game_type": config.table.game_type,
            "pins": config.table.pins,
            "collision_threshold": config.table.collision_threshold
        }
        
        # Initialize EventDetector
        detector = EventDetector(table_bounds=table_config)
        
        # Verify configuration was loaded correctly
        assert detector.table_bounds is not None
        assert detector.collision_threshold > 0
        
        # Verify expected values from config.yaml
        assert detector.table_bounds["x_min"] == 100
        assert detector.table_bounds["x_max"] == 1180
        assert detector.table_bounds["y_min"] == 50
        assert detector.table_bounds["y_max"] == 670
        assert detector.collision_threshold == 35.0
        # Config uses 5pin mode with no pockets
        assert detector.game_type == "5pin"
        assert len(detector.pockets) == 0
    
    def test_event_detector_pocket_configuration_from_yaml(self):
        """Verify pocket configuration works when game_type is pool."""
        # Create a pool-type config explicitly
        table_config = {
            "bounds": {"x_min": 100, "x_max": 1180, "y_min": 50, "y_max": 670},
            "pockets": [
                {"name": "corner_tl", "position": [100, 50], "radius": 40},
                {"name": "corner_tr", "position": [1180, 50], "radius": 40},
                {"name": "side_t", "position": [640, 50], "radius": 40},
                {"name": "corner_bl", "position": [100, 670], "radius": 40},
                {"name": "corner_br", "position": [1180, 670], "radius": 40},
                {"name": "side_b", "position": [640, 670], "radius": 40},
            ],
            "game_type": "pool",
            "collision_threshold": 35.0
        }
        
        detector = EventDetector(table_bounds=table_config)
        
        # Verify all 6 pockets are configured
        assert len(detector.pockets) == 6
        
        # Verify pocket names
        pocket_names = [p["name"] for p in detector.pockets]
        expected_names = ["corner_tl", "corner_tr", "side_t", "corner_bl", "corner_br", "side_b"]
        assert set(pocket_names) == set(expected_names)
        
        # Verify pocket structure
        for pocket in detector.pockets:
            assert "name" in pocket
            assert "position" in pocket
            assert "radius" in pocket
            assert len(pocket["position"]) == 2
            assert isinstance(pocket["radius"], (int, float))
    
    def test_event_detector_with_custom_table_config(self):
        """Verify EventDetector works with custom TableConfig."""
        # Create custom table configuration
        custom_table = TableConfig(
            bounds={
                "x_min": 50,
                "x_max": 1000,
                "y_min": 25,
                "y_max": 500
            },
            pockets=[
                {"name": "corner_tl", "position": [50, 25], "radius": 30},
                {"name": "corner_tr", "position": [1000, 25], "radius": 30},
            ],
            collision_threshold=40.0
        )
        
        # Prepare configuration for EventDetector
        table_config = {
            "bounds": custom_table.bounds,
            "pockets": custom_table.pockets,
            "collision_threshold": custom_table.collision_threshold
        }
        
        # Initialize EventDetector
        detector = EventDetector(table_bounds=table_config)
        
        # Verify custom configuration
        assert detector.table_bounds["x_min"] == 50
        assert detector.table_bounds["x_max"] == 1000
        assert detector.collision_threshold == 40.0
        assert len(detector.pockets) == 2
