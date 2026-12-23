#!/usr/bin/env python3
"""
Quick test script to show sample sizes per class after sequence creation
"""
import sys
import os
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SystemConfig
from main import BlockchainFederatedIncentiveSystem

def main():
    logger.info("=" * 80)
    logger.info("Testing Sample Size Output After Sequence Creation")
    logger.info("=" * 80)
    
    # Initialize system
    config = SystemConfig()
    system = BlockchainFederatedIncentiveSystem(config)
    
    # Initialize system components
    logger.info("Initializing system components...")
    if not system.initialize_system():
        logger.error("System initialization failed")
        return
    
    # Run preprocessing (this will show the sample size output)
    logger.info("\n🔍 Running preprocessing to show sample sizes per class...")
    logger.info("=" * 80)
    
    try:
        success = system.preprocess_data(skip_saved_test_set=False)
        if success:
            logger.info("\n✅ Preprocessing completed successfully!")
            logger.info("Check the output above for 'SAMPLE SIZE PER CLASS' tables")
        else:
            logger.error("❌ Preprocessing failed")
    except Exception as e:
        logger.error(f"❌ Error during preprocessing: {str(e)}")
        import traceback
        traceback.print_exc()
    
    # Cleanup
    system.cleanup()

if __name__ == "__main__":
    main()

