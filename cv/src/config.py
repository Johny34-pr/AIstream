import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml


@dataclass
class CameraConfig:
    """Configuration for video source and frame capture."""
    source: str = "0"  # Camera index or video file path
    width: int = 1920
    height: int = 1080
    fps: int = 30
    preprocessing_mode: str = "letterbox"  # "letterbox" or "crop" for aspect ratio handling


@dataclass
class ModelConfig:
    """Configuration for detection model parameters."""
    weights_path: str = ""  # Not needed for color-based detection
    conf_threshold: float = 0.4
    iou_threshold: float = 0.5
    device: str = "cpu"
    detection_mode: str = "color"  # "color" (HSV-based) or "yolo" (deep learning)
    min_ball_diameter: int = 15  # Minimum ball diameter in pixels
    max_ball_diameter: int = 80  # Maximum ball diameter in pixels


@dataclass
class PocketLocation:
    """Configuration for a single pocket location."""
    name: str
    position: List[float]  # [x, y]
    radius: float


@dataclass
class TableConfig:
    """Configuration for table boundaries and game-specific elements."""
    bounds: Dict[str, float] = field(default_factory=lambda: {
        "x_min": 100,
        "x_max": 1180,
        "y_min": 50,
        "y_max": 670
    })
    game_type: str = "5pin"  # "5pin" (Magyar bábus biliárd: 2-3-5-3-2)
    pins: List[Dict[str, any]] = field(default_factory=lambda: [
        {"name": "pin_1", "position": [761, 783], "radius": 15, "value": 2, "color": "white"},
        {"name": "pin_2", "position": [803, 783], "radius": 15, "value": 3, "color": "white"},
        {"name": "pin_3", "position": [846, 783], "radius": 15, "value": 5, "color": "red"},
        {"name": "pin_4", "position": [889, 783], "radius": 15, "value": 3, "color": "white"},
        {"name": "pin_5", "position": [931, 783], "radius": 15, "value": 2, "color": "white"},
    ])
    pockets: List[Dict[str, any]] = field(default_factory=lambda: [])
    collision_threshold: float = 35.0  # pixels


@dataclass
class RuntimeConfig:
    """Configuration for runtime behavior and output."""
    publish_url: str = "ws://localhost:8080"
    publish_fps: int = 10
    debug: bool = False
    output_dir: str = "data/processed"
    log_level: str = "INFO"
    log_file: str = ""


@dataclass
class AppConfig:
    """Complete application configuration."""
    camera: CameraConfig = field(default_factory=CameraConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    table: TableConfig = field(default_factory=TableConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def setup_logging(config: RuntimeConfig) -> None:
    """Configure logging with optional file and console handlers.
    
    Args:
        config: Runtime configuration containing log settings
    """
    # Convert log level string to logging constant
    log_level = getattr(logging, config.log_level.upper(), logging.INFO)
    
    # Configure logging format
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Set up handlers
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if config.log_file:
        log_path = Path(config.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.insert(0, logging.FileHandler(config.log_file))
    
    # Configure root logger
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=handlers
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging configured: level={config.log_level}, file={config.log_file or 'disabled'}")


def load_config(path: Optional[str] = None) -> AppConfig:
    """Load configuration from YAML file or use defaults.
    
    Args:
        path: Optional path to YAML configuration file
        
    Returns:
        AppConfig object with loaded or default configuration
        
    Raises:
        RuntimeError: If configuration file is invalid or cannot be parsed
    """
    logger = logging.getLogger(__name__)
    
    # Use default configuration if no path provided
    if path is None:
        # Try to find config.yaml in common locations
        default_paths = [
            Path("cv/config.yaml"),
            Path("config.yaml"),
            Path(__file__).parent.parent / "config.yaml",
        ]
        for default_path in default_paths:
            if default_path.exists():
                path = str(default_path)
                logger.info(f"Auto-detected configuration file: {path}")
                break
        else:
            logger.info("No configuration file found, using default values")
            return AppConfig()
    
    # Check if file exists
    config_path = Path(path)
    if not config_path.exists():
        logger.warning(f"Configuration file not found: {path}, using default values")
        return AppConfig()
    
    # Load YAML file
    try:
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        if config_dict is None:
            logger.warning(f"Configuration file is empty: {path}, using default values")
            return AppConfig()
        
        logger.info(f"Loaded configuration from: {path}")
        
        # Parse configuration sections
        camera_config = CameraConfig(**config_dict.get('camera', {}))
        model_config = ModelConfig(**config_dict.get('model', {}))
        runtime_config = RuntimeConfig(**config_dict.get('runtime', {}))
        
        # Parse table configuration
        table_dict = config_dict.get('table', {})
        table_config = TableConfig(
            bounds=table_dict.get('bounds', TableConfig().bounds),
            game_type=table_dict.get('game_type', TableConfig().game_type),
            pins=table_dict.get('pins', TableConfig().pins),
            pockets=table_dict.get('pockets', TableConfig().pockets),
            collision_threshold=table_dict.get('collision_threshold', TableConfig().collision_threshold)
        )
        
        return AppConfig(
            camera=camera_config,
            model=model_config,
            table=table_config,
            runtime=runtime_config
        )
        
    except yaml.YAMLError as e:
        error_msg = f"Invalid YAML format in configuration file: {path}\n{str(e)}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)
    except TypeError as e:
        error_msg = f"Invalid configuration structure in file: {path}\n{str(e)}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)
    except Exception as e:
        error_msg = f"Failed to load configuration from: {path}\n{str(e)}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)
