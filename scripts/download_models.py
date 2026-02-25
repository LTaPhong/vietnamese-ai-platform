"""
Script to download required models
"""

import os
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_models():
    """Download all required models"""
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    
    logger.info("Downloading models...")
    logger.info("Note: Models will be downloaded on first use")
    logger.info("This may take some time depending on your internet connection")
    
    # Models will be downloaded automatically on first use
    # This script just creates the directory structure
    logger.info(f"Models directory: {models_dir}")
    logger.info("Setup complete!")


if __name__ == "__main__":
    download_models()
