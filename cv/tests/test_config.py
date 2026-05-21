"""Unit tests for configuration loading and validation."""

import logging
import tempfile
from pathlib import Path

import pytest
import yaml

from cv.src.config import (
    AppConfig,
    CameraConfig,
    ModelConfig,
    RuntimeConfig,
    TableConfig,
    load_config,
    setup_logging,
)


class TestConfigDataclasses:
    """Test configuration dataclass initialization."""
    
    def test_camera_config_defaults(self):
        """Verify CameraConfig has correct default values."""
        config = CameraConfig()
        assert config.source == "0"
        assert config.width == 1920
        assert config.height == 1080
        assert config.fps == 30
    
    def test_model_config_defaults(self):
        """Verify ModelConfig has correct default values."""
        config = ModelConfig()
        assert config.weights_path == ""
        assert config.conf_threshold == 0.4
        assert config.iou_threshold == 0.5
        assert config.device == "cpu"
        assert config.detection_mode == "color"
    
    def test_runtime_config_defaults(self):
        """Verify RuntimeConfig has correct default values."""
        config = RuntimeConfig()
        assert config.publish_url == "ws://localhost:8080"
        assert config.publish_fps == 10
        assert config.debug is False
        assert config.output_dir == "data/processed"
        assert config.log_level == "INFO"
        assert config.log_file == "logs/pipeline.log"
    
    def test_table_config_defaults(self):
        """Verify TableConfig has correct default values."""
        config = TableConfig()
        assert config.bounds["x_min"] == 100
        assert config.bounds["x_max"] == 1180
        assert config.bounds["y_min"] == 50
        assert config.bounds["y_max"] == 670
        assert config.game_type == "5pin"
        assert config.pockets == []
        assert config.collision_threshold == 35.0
    
    def test_app_config_composition(self):
        """Verify AppConfig composes all sub-configs correctly."""
        config = AppConfig()
        assert isinstance(config.camera, CameraConfig)
        assert isinstance(config.model, ModelConfig)
        assert isinstance(config.table, TableConfig)
        assert isinstance(config.runtime, RuntimeConfig)


class TestConfigLoading:
    """Test configuration loading from YAML files."""
    
    def test_load_config_no_path_uses_defaults(self):
        """Verify load_config auto-detects config.yaml or uses defaults."""
        config = load_config(None)
        assert isinstance(config, AppConfig)
        # May load cv/config.yaml if it exists, or use defaults
        assert config.model.conf_threshold == 0.4 or config.model.conf_threshold == 0.25
    
    def test_load_config_nonexistent_file_uses_defaults(self):
        """Verify load_config returns defaults when file doesn't exist."""
        config = load_config("nonexistent_file.yaml")
        assert isinstance(config, AppConfig)
    
    def test_load_config_valid_yaml(self):
        """Verify load_config correctly parses valid YAML file."""
        # Create temporary YAML file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml_content = {
                'camera': {
                    'source': 'test_video.mp4',
                    'width': 640,
                    'height': 480,
                    'fps': 15
                },
                'model': {
                    'weights_path': 'custom_model.pt',
                    'conf_threshold': 0.6,
                    'iou_threshold': 0.4,
                    'device': 'cpu'
                },
                'runtime': {
                    'publish_url': 'ws://test:9090',
                    'publish_fps': 5,
                    'debug': True,
                    'output_dir': 'test_output',
                    'log_level': 'DEBUG',
                    'log_file': 'test.log'
                }
            }
            yaml.dump(yaml_content, f)
            temp_path = f.name
        
        try:
            config = load_config(temp_path)
            
            # Verify camera config
            assert config.camera.source == 'test_video.mp4'
            assert config.camera.width == 640
            assert config.camera.height == 480
            assert config.camera.fps == 15
            
            # Verify model config
            assert config.model.weights_path == 'custom_model.pt'
            assert config.model.conf_threshold == 0.6
            assert config.model.iou_threshold == 0.4
            assert config.model.device == 'cpu'
            
            # Verify runtime config
            assert config.runtime.publish_url == 'ws://test:9090'
            assert config.runtime.publish_fps == 5
            assert config.runtime.debug is True
            assert config.runtime.output_dir == 'test_output'
            assert config.runtime.log_level == 'DEBUG'
            assert config.runtime.log_file == 'test.log'
        finally:
            Path(temp_path).unlink()
    
    def test_load_config_partial_yaml_uses_defaults(self):
        """Verify load_config uses defaults for missing sections."""
        # Create temporary YAML file with only camera config
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml_content = {
                'camera': {
                    'source': 'partial_test.mp4'
                }
            }
            yaml.dump(yaml_content, f)
            temp_path = f.name
        
        try:
            config = load_config(temp_path)
            
            # Verify camera config is loaded
            assert config.camera.source == 'partial_test.mp4'
            
            # Verify other configs use defaults
            assert config.camera.width == 1920  # Default
            assert config.model.conf_threshold == 0.4  # Default
            assert config.runtime.debug is False  # Default
        finally:
            Path(temp_path).unlink()
    
    def test_load_config_invalid_yaml_raises_error(self):
        """Verify load_config raises RuntimeError for invalid YAML."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("invalid: yaml: content: [")
            temp_path = f.name
        
        try:
            with pytest.raises(RuntimeError, match="Invalid YAML format"):
                load_config(temp_path)
        finally:
            Path(temp_path).unlink()
    
    def test_load_config_invalid_structure_raises_error(self):
        """Verify load_config raises RuntimeError for invalid config structure."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml_content = {
                'camera': {
                    'width': 'not_a_number',  # Invalid type
                    'invalid_field': 'value'  # Unknown field
                }
            }
            yaml.dump(yaml_content, f)
            temp_path = f.name
        
        try:
            # This should raise TypeError when trying to pass invalid arguments
            with pytest.raises(RuntimeError, match="Invalid configuration structure|Failed to load configuration"):
                load_config(temp_path)
        finally:
            Path(temp_path).unlink()


class TestLoggingSetup:
    """Test logging configuration."""
    
    def test_setup_logging_creates_log_directory(self):
        """Verify setup_logging creates log directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "subdir" / "test.log"
            config = RuntimeConfig(log_file=str(log_file))
            
            setup_logging(config)
            
            assert log_file.parent.exists()
    
    def test_setup_logging_configures_handlers(self):
        """Verify setup_logging configures file and console handlers."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "test.log"
            config = RuntimeConfig(log_file=str(log_file), log_level="DEBUG")
            
            setup_logging(config)
            
            # Verify log file is created
            logger = logging.getLogger("test_logger")
            logger.info("Test message")
            
            assert log_file.exists()
    
    def test_setup_logging_respects_log_level(self):
        """Verify setup_logging sets correct log level."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "test.log"
            config = RuntimeConfig(log_file=str(log_file), log_level="WARNING")
            
            setup_logging(config)
            
            # Get root logger level
            root_logger = logging.getLogger()
            assert root_logger.level == logging.WARNING
