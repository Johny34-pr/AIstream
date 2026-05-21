import argparse
import logging

from .config import load_config, setup_logging
from .pipeline.pipeline import Pipeline


def _apply_overrides(config, args) -> None:
    """Apply command-line argument overrides to configuration.
    
    Args:
        config: AppConfig object to modify
        args: Parsed command-line arguments
    """
    if args.config is not None:
        # Config file is loaded separately, this is just for reference
        pass
    if args.source is not None:
        config.camera.source = args.source
    if args.width is not None:
        config.camera.width = args.width
    if args.height is not None:
        config.camera.height = args.height
    if args.fps is not None:
        config.camera.fps = args.fps
    if args.publish_url is not None:
        config.runtime.publish_url = args.publish_url
    if args.debug:
        config.runtime.debug = True
        config.runtime.log_level = "DEBUG"


def main() -> None:
    """Main entry point for the CV pipeline application."""
    parser = argparse.ArgumentParser(
        description="AIstream CV pipeline for billiard video analysis"
    )
    parser.add_argument(
        "--config", 
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--source", 
        help="Camera index or video file path (overrides config)"
    )
    parser.add_argument(
        "--width", 
        type=int, 
        help="Capture width (overrides config)"
    )
    parser.add_argument(
        "--height", 
        type=int, 
        help="Capture height (overrides config)"
    )
    parser.add_argument(
        "--fps", 
        type=int, 
        help="Capture FPS (overrides config)"
    )
    parser.add_argument(
        "--publish-url", 
        dest="publish_url", 
        help="Backend WebSocket URL (overrides config)"
    )
    parser.add_argument(
        "--debug", 
        action="store_true", 
        help="Enable debug mode with verbose logging"
    )
    args = parser.parse_args()

    # Load configuration from file or use defaults
    try:
        config = load_config(args.config)
    except RuntimeError as e:
        print(f"Error loading configuration: {e}")
        return
    
    # Apply command-line overrides
    _apply_overrides(config, args)
    
    # Set up logging
    setup_logging(config.runtime)
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("AIstream CV Pipeline - Starting")
    logger.info("=" * 60)
    logger.info(f"Video source: {config.camera.source}")
    logger.info(f"Resolution: {config.camera.width}x{config.camera.height}")
    logger.info(f"Model: {config.model.weights_path}")
    logger.info(f"Debug mode: {config.runtime.debug}")
    
    # Create and run pipeline
    try:
        pipeline = Pipeline(config)
        pipeline.run()
        logger.info("Pipeline completed successfully")
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
